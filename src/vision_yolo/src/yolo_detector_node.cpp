/**
 * YOLOv8(ncnn int8) 橘子/小球检测节点
 *
 * 与 vision_pkg/ball_detector_node 接口完全一致:
 *   /image_raw  (BEST_EFFORT, 1)  ->  /balls_pixel, /ball_pixel, /ball_pos, /get_goal
 *
 * 像素直径: d = (W + H) / 2
 * 深度:     depth = BALL_DIAMETER * f_eq / (d * diameter_scale)
 *
 * 推理在独立线程中进行, 回调只保存最新帧, 因此发布频率 = 推理频率(约 4~5Hz)。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <arm_msg/msg/arm_joint_angles.hpp>
#include <target_msg/srv/get_goal.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include "net.h"

namespace
{
constexpr int kInputSize = 416;
constexpr int kNumAnchors = 3549;  // 52*52 + 26*26 + 13*13
constexpr int kNumChannels = 5;    // 4 box + 1 cls

// 锁定参数 (与 Python 版一致)
constexpr float kLockRadiusRatio = 1.5f;
constexpr float kLockRadiusMin = 60.0f;
constexpr double kLockHoldTime = 1.0;
constexpr double kGoalMaxAge = 0.5;  // 目标必须在最近 0.5s 内被检测到 (约 1~2 帧, 与 Python 版"当前帧可见"对齐)
constexpr double kJointMaxAge = 0.5;  // 关节角超过 0.5s 未更新则视为失效 (串口断开)
constexpr const char * kWindowName = "YOLO orange detector";

struct Detection
{
  float cx = 0.f;
  float cy = 0.f;
  float w = 0.f;
  float h = 0.f;
  float score = 0.f;
  float diameter() const { return (w + h) * 0.5f; }
};

struct Pose3
{
  double R[3][3];
  double t[3];
};

Pose3 compose(const Pose3 & a, const Pose3 & b)
{
  Pose3 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.R[i][j] = 0.0;
      for (int k = 0; k < 3; ++k) {
        out.R[i][j] += a.R[i][k] * b.R[k][j];
      }
    }
    out.t[i] = a.t[i];
    for (int k = 0; k < 3; ++k) {
      out.t[i] += a.R[i][k] * b.t[k];
    }
  }
  return out;
}

Pose3 make_pose(double R[3][3], double tx, double ty, double tz)
{
  Pose3 p{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      p.R[i][j] = R[i][j];
    }
  }
  p.t[0] = tx;
  p.t[1] = ty;
  p.t[2] = tz;
  return p;
}

void Rz(double q, double R[3][3])
{
  const double c = std::cos(q), s = std::sin(q);
  R[0][0] = c; R[0][1] = -s; R[0][2] = 0;
  R[1][0] = s; R[1][1] = c;  R[1][2] = 0;
  R[2][0] = 0; R[2][1] = 0;  R[2][2] = 1;
}

void Ry(double q, double R[3][3])
{
  const double c = std::cos(q), s = std::sin(q);
  R[0][0] = c;  R[0][1] = 0; R[0][2] = s;
  R[1][0] = 0;  R[1][1] = 1; R[1][2] = 0;
  R[2][0] = -s; R[2][1] = 0; R[2][2] = c;
}

/** 正运动学: q1~q4 -> link4 位姿 (移植自 arm_pkg/ik_solver.forward_kinematics_link4) */
Pose3 forward_kinematics_link4(const std::vector<double> & q)
{
  double R1[3][3], Rz1[3][3], R2[3][3], Ry2[3][3], R3[3][3], R4[3][3];
  Rz(M_PI, Rz1);
  Rz(q[0], R1);
  double Rtmp[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Rtmp[i][j] = 0.0;
      for (int k = 0; k < 3; ++k) Rtmp[i][j] += Rz1[i][k] * R1[k][j];
    }
  }
  Pose3 T = make_pose(Rtmp, 0.0, -0.01, 0.056);

  Ry(-M_PI / 2.0, Ry2);
  Rz(q[1], R2);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Rtmp[i][j] = 0.0;
      for (int k = 0; k < 3; ++k) Rtmp[i][j] += Ry2[i][k] * R2[k][j];
    }
  }
  T = compose(T, make_pose(Rtmp, 0.02525, 0.0, 0.0365));

  Rz(-q[2], R3);
  T = compose(T, make_pose(R3, 0.104, 0.0, 0.0));

  Rz(q[3], R4);
  T = compose(T, make_pose(R4, 0.074, 0.0, 0.0));
  return T;
}

float iou(const Detection & a, const Detection & b)
{
  const float ax0 = a.cx - a.w * 0.5f, ay0 = a.cy - a.h * 0.5f;
  const float ax1 = a.cx + a.w * 0.5f, ay1 = a.cy + a.h * 0.5f;
  const float bx0 = b.cx - b.w * 0.5f, by0 = b.cy - b.h * 0.5f;
  const float bx1 = b.cx + b.w * 0.5f, by1 = b.cy + b.h * 0.5f;
  const float iw = std::max(0.f, std::min(ax1, bx1) - std::max(ax0, bx0));
  const float ih = std::max(0.f, std::min(ay1, by1) - std::max(ay0, by0));
  const float inter = iw * ih;
  const float uni = a.w * a.h + b.w * b.h - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

}  // namespace

class YoloDetectorNode : public rclcpp::Node
{
public:
  YoloDetectorNode()
  : Node("yolo_detector_node")
  {
    conf_thres_ = declare_parameter("conf_thres", 0.5);
    nms_thres_ = declare_parameter("nms_thres", 0.45);
    ball_diameter_ = declare_parameter("ball_diameter", 0.041);
    diameter_scale_ = declare_parameter("diameter_scale", 1.0);
    int num_threads = declare_parameter("num_threads", 4);
    show_window_ = declare_parameter("show_window", true) &&
      std::getenv("DISPLAY") != nullptr;  // 无显示环境 (SSH/无头) 自动关闭
    if (show_window_) {
      RCLCPP_INFO(get_logger(), "已启用实时画面窗口 (关闭: -p show_window:=false)");
      // 30Hz 在主线程刷新窗口 (推理线程只负责画, 避免 GTK 跨线程阻塞)
      display_timer_ = create_wall_timer(
        std::chrono::milliseconds(33), [this] { show_window_tick(); });
    } else {
      RCLCPP_INFO(get_logger(), "未检测到 DISPLAY 或已关闭, 不显示画面窗口");
    }
    std::string model_dir = declare_parameter("model_dir", std::string(""));
    std::string model_prefix = declare_parameter("model_prefix",
        std::string("orange_yolov8n_416_int8"));

    if (model_dir.empty()) {
      model_dir = ament_index_cpp::get_package_share_directory("vision_yolo") + "/model";
    }
    std::string param_path = model_dir + "/" + model_prefix + ".param";
    std::string bin_path = model_dir + "/" + model_prefix + ".bin";

    net_.opt.num_threads = num_threads;
    net_.opt.use_vulkan_compute = false;
    net_.opt.use_int8_inference = true;

    if (net_.load_param(param_path.c_str()) != 0) {
      RCLCPP_ERROR(get_logger(), "加载 param 失败: %s", param_path.c_str());
      throw std::runtime_error("ncnn param load failed");
    }
    if (net_.load_model(bin_path.c_str()) != 0) {
      RCLCPP_ERROR(get_logger(), "加载 bin 失败: %s", bin_path.c_str());
      throw std::runtime_error("ncnn model load failed");
    }
    RCLCPP_INFO(get_logger(), "模型已加载: %s", param_path.c_str());

    load_calibration();

    auto qos = rclcpp::QoS(rclcpp::KeepLast(1));
    qos.best_effort();
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "/image_raw", qos, std::bind(&YoloDetectorNode::image_callback, this, std::placeholders::_1));

    joint_sub_ = create_subscription<arm_msg::msg::ArmJointAngles>(
      "/joint_msg", 10,
      [this](arm_msg::msg::ArmJointAngles::SharedPtr msg) {
        std::lock_guard<std::mutex> lk(state_mtx_);
        joint_received_ = true;
        joint_last_seen_ = std::chrono::steady_clock::now();
        angles_.assign(msg->angles.begin(),
          msg->angles.begin() + std::min<size_t>(5, msg->angles.size()));
        while (angles_.size() < 5) angles_.push_back(0.0);
      });

    pixel_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>("/ball_pixel", 10);
    balls_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>("/balls_pixel", 10);
    pos_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>("/ball_pos", 10);

    goal_srv_ = create_service<target_msg::srv::GetGoal>(
      "/get_goal",
      std::bind(&YoloDetectorNode::get_goal_callback, this,
        std::placeholders::_1, std::placeholders::_2));

    worker_ = std::thread(&YoloDetectorNode::worker_loop, this);

    RCLCPP_INFO(get_logger(),
      "YOLO 检测节点启动: f=%.1f, handeye=%s, conf=%.2f, d_scale=%.3f",
      f_eq_, has_handeye_ ? "ok" : "missing", conf_thres_, diameter_scale_);
  }

  ~YoloDetectorNode() override
  {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (show_window_) cv::destroyWindow(kWindowName);
  }

private:
  void load_calibration()
  {
    std::string share;
    try {
      share = ament_index_cpp::get_package_share_directory("vision_pkg");
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "vision_pkg share 不可用: %s", e.what());
      return;
    }

    cv::FileStorage fs(share + "/camera_intrinsic.xml", cv::FileStorage::READ);
    if (fs.isOpened()) {
      fs["K"] >> K_;
      cv::Mat dist;
      fs["distortion"] >> dist;
      if (!dist.empty()) distortion_ = dist.reshape(1, 1).clone();
      fs.release();
    }
    if (!K_.empty()) {
      fx_ = K_.at<double>(0, 0);
      fy_ = K_.at<double>(1, 1);
      cx0_ = K_.at<double>(0, 2);
      cy0_ = K_.at<double>(1, 2);
      f_eq_ = std::sqrt(fx_ * fy_);
    } else {
      RCLCPP_WARN(get_logger(), "相机内参缺失");
    }

    cv::FileStorage he(share + "/hand_eye_result.xml", cv::FileStorage::READ);
    if (he.isOpened()) {
      cv::Mat R, t;
      he["R"] >> R;
      he["t"] >> t;
      he.release();
      if (R.rows == 3 && R.cols == 3 && t.total() >= 3) {
        cv::Mat Rd;
        R.convertTo(Rd, CV_64F);
        std::memcpy(R_cam2link4_, Rd.ptr<double>(), 9 * sizeof(double));
        cv::Mat td;
        t.reshape(1, 1).convertTo(td, CV_64F);
        for (int i = 0; i < 3; ++i) t_cam2link4_[i] = td.at<double>(0, i);
        has_handeye_ = true;
      }
    } else {
      RCLCPP_WARN(get_logger(), "手眼标定文件缺失");
    }
  }

  void image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      cv::Mat frame = cv_bridge::toCvCopy(msg, "bgr8")->image;
      {
        std::lock_guard<std::mutex> lk(mtx_);
        latest_frame_ = std::move(frame);
        has_frame_ = true;
      }
      cv_.notify_one();
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "图像转换失败: %s", e.what());
    }
  }

  void worker_loop()
  {
    while (true) {
      cv::Mat frame;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this] { return stop_ || has_frame_; });
        if (stop_) return;
        frame = std::move(latest_frame_);
        has_frame_ = false;
      }
      process_frame(frame);
      const auto now = std::chrono::steady_clock::now();
      if (last_proc_.time_since_epoch().count() > 0) {
        const double dt = std::chrono::duration<double>(now - last_proc_).count();
        if (dt > 0) view_fps_ = 0.8 * view_fps_ + 0.2 / dt;
      }
      last_proc_ = now;
    }
  }

  /** ncnn 输出读取: out0 布局为 (5, 3549) 或 (3549, 5) */
  float out_at(const ncnn::Mat & out, int c, int i, bool ch_rows) const
  {
    if (out.dims == 2) {
      return ch_rows ? out.row(c)[i] : out.row(i)[c];
    }
    return out.channel(0).row(c)[i];
  }

  std::vector<Detection> forward(const cv::Mat & frame)
  {
    std::vector<Detection> dets;
    dets.reserve(16);
    if (frame.empty() || K_.empty()) return dets;

    const int img_w = frame.cols, img_h = frame.rows;
    const float scale = std::min(static_cast<float>(kInputSize) / img_w,
                                 static_cast<float>(kInputSize) / img_h);
    const int new_w = std::max(1, static_cast<int>(std::round(img_w * scale)));
    const int new_h = std::max(1, static_cast<int>(std::round(img_h * scale)));
    const int pad_w = kInputSize - new_w;
    const int pad_h = kInputSize - new_h;

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(
      frame.data, ncnn::Mat::PIXEL_BGR2RGB, img_w, img_h, new_w, new_h);
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, pad_h / 2, pad_h - pad_h / 2,
      pad_w / 2, pad_w - pad_w / 2, ncnn::BORDER_CONSTANT, 114.f);
    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in_pad.substract_mean_normalize(nullptr, norm_vals);

    const char * in_name = net_.input_names().empty() ? "in0" : net_.input_names()[0];
    const char * out_name = net_.output_names().empty() ? "out0" : net_.output_names()[0];

    ncnn::Extractor ex = net_.create_extractor();
    ex.input(in_name, in_pad);
    ncnn::Mat out;
    if (ex.extract(out_name, out) != 0) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "推理失败");
      return dets;
    }
    if (out.elempack != 1) {
      ncnn::Mat unpacked;
      ncnn::convert_packing(out, unpacked, 1);
      out = unpacked;
    }

    if (!shape_logged_) {
      RCLCPP_INFO(get_logger(), "out0: dims=%d w=%d h=%d c=%d",
        out.dims, out.w, out.h, out.c);
      shape_logged_ = true;
    }
    int anchors = kNumAnchors;
    int channels = kNumChannels;
    bool ch_rows = true;
    if (out.dims == 2) {
      if (out.w == anchors) {
        ch_rows = true;
        channels = out.h;
      } else {
        ch_rows = false;
        anchors = out.h;
        channels = out.w;
      }
    } else {
      anchors = out.w;
      channels = out.h;
    }
    if (channels < 5 || anchors != kNumAnchors) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "输出形状异常: anchors=%d channels=%d", anchors, channels);
      return dets;
    }

    // out0 已经是解码后的 xywh (416 画布像素): ch0=cx, ch1=cy, ch2=w, ch3=h, ch4=score
    for (int idx = 0; idx < anchors; ++idx) {
      const float score = out_at(out, 4, idx, ch_rows);
      if (score < conf_thres_) continue;

      const float gcx = out_at(out, 0, idx, ch_rows);
      const float gcy = out_at(out, 1, idx, ch_rows);
      const float gw_box = out_at(out, 2, idx, ch_rows);
      const float gh_box = out_at(out, 3, idx, ch_rows);

      Detection d;
      const float pad_x = static_cast<float>(pad_w / 2);  // 与 copy_make_border 的整数偏移一致
      const float pad_y = static_cast<float>(pad_h / 2);
      float x0 = (gcx - gw_box * 0.5f - pad_x) / scale;
      float y0 = (gcy - gh_box * 0.5f - pad_y) / scale;
      float x1 = (gcx + gw_box * 0.5f - pad_x) / scale;
      float y1 = (gcy + gh_box * 0.5f - pad_y) / scale;
      x0 = std::clamp(x0, 0.f, static_cast<float>(img_w));
      y0 = std::clamp(y0, 0.f, static_cast<float>(img_h));
      x1 = std::clamp(x1, 0.f, static_cast<float>(img_w));
      y1 = std::clamp(y1, 0.f, static_cast<float>(img_h));
      if (x1 - x0 < 2.f || y1 - y0 < 2.f) continue;

      d.cx = (x0 + x1) * 0.5f;
      d.cy = (y0 + y1) * 0.5f;
      d.w = x1 - x0;
      d.h = y1 - y0;
      d.score = score;
      dets.push_back(d);
    }

    std::sort(dets.begin(), dets.end(),
      [](const Detection & a, const Detection & b) { return a.score > b.score; });

    std::vector<Detection> kept;
    std::vector<bool> removed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
      if (removed[i]) continue;
      kept.push_back(dets[i]);
      for (size_t j = i + 1; j < dets.size(); ++j) {
        if (!removed[j] && iou(dets[i], dets[j]) > nms_thres_) removed[j] = true;
      }
    }

    std::sort(kept.begin(), kept.end(),
      [](const Detection & a, const Detection & b) { return a.diameter() > b.diameter(); });
    return kept;
  }

  void process_frame(const cv::Mat & frame)
  {
    std::vector<Detection> dets = forward(frame);

    // ── 锁定逻辑 (移植自 Python 版): 持续追踪同一目标, 防止多球时反复切换 ──
    const auto now = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      if (!dets.empty()) {
        if (has_tracked_) {
          const float lock_r = std::max(tracked_.diameter() * kLockRadiusRatio, kLockRadiusMin);
          int best = -1;
          float best_d = 1e9f;
          for (size_t i = 0; i < dets.size(); ++i) {
            const float dist = std::hypot(dets[i].cx - tracked_.cx, dets[i].cy - tracked_.cy);
            if (dist < best_d) {
              best_d = dist;
              best = static_cast<int>(i);
            }
          }
          if (best >= 0 && best_d <= lock_r) {
            tracked_ = dets[best];
          } else {
            tracked_ = dets[0];
          }
        } else {
          tracked_ = dets[0];
        }
        has_tracked_ = true;
        tracked_last_seen_ = now;
      } else if (has_tracked_) {
        if (now - tracked_last_seen_ > std::chrono::duration<double>(kLockHoldTime)) {
          has_tracked_ = false;
        }
      }
    }

    publish(dets);
    draw_debug(frame, dets);
  }

  /** 本地窗口显示 (VNC/桌面环境): 检测框 + 中心十字 + 帧率 */
  void draw_debug(const cv::Mat & frame, const std::vector<Detection> & dets)
  {
    if (!show_window_) return;
    cv::Mat vis = frame.clone();
    const int cx0 = vis.cols / 2, cy0 = vis.rows / 2;
    cv::line(vis, {cx0 - 20, cy0}, {cx0 + 20, cy0}, {200, 200, 0}, 1);
    cv::line(vis, {cx0, cy0 - 20}, {cx0, cy0 + 20}, {200, 200, 0}, 1);
    for (const auto & d : dets) {
      const cv::Rect box(static_cast<int>(d.cx - d.w / 2), static_cast<int>(d.cy - d.h / 2),
        static_cast<int>(d.w), static_cast<int>(d.h));
      cv::rectangle(vis, box, {0, 255, 0}, 2);
      cv::putText(vis, cv::format("d=%.0fpx", d.diameter()),
        {box.x, std::max(box.y - 6, 12)},
        cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 255, 0}, 1, cv::LINE_AA);
    }
    cv::putText(vis, cv::format("%.1f fps  balls=%zu", view_fps_, dets.size()),
      {8, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 255}, 2, cv::LINE_AA);

    // 基座系坐标叠加 (cm), 超过 1s 未更新视为无效
    double bx = 0, by = 0, bz = 0;
    bool has_base = false;
    {
      std::lock_guard<std::mutex> lk(base_mtx_);
      const double age = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - last_base_time_).count();
      if (has_base_ && age < 1.0) {
        bx = last_base_[0] * 100.0;
        by = last_base_[1] * 100.0;
        bz = last_base_[2] * 100.0;
        has_base = true;
      }
    }
    if (has_base) {
      cv::putText(vis, cv::format("X=%.1f  Y=%.1f  Z=%.1f cm", bx, by, bz),
        {8, 46}, cv::FONT_HERSHEY_SIMPLEX, 0.62, {0, 255, 255}, 2, cv::LINE_AA);
    } else {
      cv::putText(vis, "XYZ: --", {8, 46},
        cv::FONT_HERSHEY_SIMPLEX, 0.62, {0, 165, 255}, 2, cv::LINE_AA);
    }
    try {
      std::lock_guard<std::mutex> lk(vis_mtx_);
      latest_vis_ = vis;
      has_vis_ = true;
    } catch (const cv::Exception &) {
      show_window_ = false;
      RCLCPP_WARN(get_logger(), "画面缓存失败, 关闭显示");
    }
  }

  /** 显示必须在主线程 (executor) 调用, GTK 后端在推理线程里 waitKey 会阻塞 */
  void show_window_tick()
  {
    cv::Mat vis;
    {
      std::lock_guard<std::mutex> lk(vis_mtx_);
      if (!has_vis_) return;
      vis = latest_vis_;
    }
    try {
      cv::imshow(kWindowName, vis);
      cv::waitKey(1);
    } catch (const cv::Exception &) {
      show_window_ = false;
      RCLCPP_WARN(get_logger(), "无法打开显示窗口, 后续不再显示");
    }
  }

  void publish(const std::vector<Detection> & dets)
  {
    std_msgs::msg::Float32MultiArray balls_msg;
    for (const auto & d : dets) {
      balls_msg.data.push_back(d.cx);
      balls_msg.data.push_back(d.cy);
      balls_msg.data.push_back(d.diameter());
    }
    balls_pub_->publish(balls_msg);

    std_msgs::msg::Float32MultiArray px_msg;
    // 当前帧没有检测到球: 必须立即发哨兵 (与 Python 版一致)。
    // 锁定状态只在内部保持 1s, 不能把缓存坐标当成本帧结果发布,
    // 否则 arm 会以为球还在, 底盘也会拿着过期 /ball_pos 继续追。
    if (dets.empty()) {
      px_msg.data = {-1.f, -1.f, 0.f};
      pixel_pub_->publish(px_msg);
      std::lock_guard<std::mutex> lk(base_mtx_);
      has_base_ = false;
      return;
    }

    Detection tracked;
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      tracked = tracked_;
    }

    px_msg.data = {tracked.cx, tracked.cy, tracked.diameter()};
    pixel_pub_->publish(px_msg);

    double base[3];
    if (pixel_to_base(tracked.cx, tracked.cy, tracked.diameter(), base)) {
      std_msgs::msg::Float32MultiArray pos_msg;
      pos_msg.data = {static_cast<float>(base[0]), static_cast<float>(base[1]),
        static_cast<float>(base[2])};
      pos_pub_->publish(pos_msg);
      std::lock_guard<std::mutex> lk(base_mtx_);
      last_base_[0] = base[0];
      last_base_[1] = base[1];
      last_base_[2] = base[2];
      last_base_time_ = std::chrono::steady_clock::now();
      has_base_ = true;
    }
  }

  bool pixel_to_base(float cx, float cy, float diameter, double out[3])
  {
    if (K_.empty() || diameter <= 0.f || !has_handeye_) {
      return false;
    }
    std::vector<double> angles;
    bool joint_stale = false;
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      if (!joint_received_ || angles_.size() < 4) return false;
      const double age = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - joint_last_seen_).count();
      if (age > kJointMaxAge) {
        joint_stale = true;
      } else {
        angles = angles_;
      }
    }
    if (joint_stale) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "/joint_msg 超过 %.1fs 未更新, 暂停 /ball_pos 与 /get_goal", kJointMaxAge);
      return false;
    }
    const double d_eff = static_cast<double>(diameter) * diameter_scale_;
    const double depth = (ball_diameter_ * f_eq_) / d_eff;
    if (depth <= 0.0) return false;

    // 去畸变(单点): 像素 -> 归一化坐标
    double xn = (cx - cx0_) / fx_;
    double yn = (cy - cy0_) / fy_;
    if (!distortion_.empty()) {
      std::vector<cv::Point2f> src{cv::Point2f(cx, cy)};
      std::vector<cv::Point2f> dst;
      cv::undistortPoints(src, dst, K_, distortion_);
      xn = dst[0].x;
      yn = dst[0].y;
    }

    double p_cam[3] = {xn * depth, yn * depth, depth};
    double p_link4[3];
    for (int i = 0; i < 3; ++i) {
      p_link4[i] = t_cam2link4_[i];
      for (int j = 0; j < 3; ++j) p_link4[i] += R_cam2link4_[i][j] * p_cam[j];
    }

    const Pose3 T = forward_kinematics_link4(angles_);
    for (int i = 0; i < 3; ++i) {
      out[i] = T.t[i];
      for (int j = 0; j < 3; ++j) out[i] += T.R[i][j] * p_link4[j];
    }
    out[2] = std::max(out[2], -0.11);  // 机械臂最低可达 -11cm
    return true;
  }

  void get_goal_callback(
    const std::shared_ptr<target_msg::srv::GetGoal::Request>,
    std::shared_ptr<target_msg::srv::GetGoal::Response> response)
  {
    response->success = false;
    Detection tracked;
    bool has_tracked;
    std::chrono::steady_clock::time_point last_seen;
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      has_tracked = has_tracked_;
      tracked = tracked_;
      last_seen = tracked_last_seen_;
    }
    if (!has_tracked) {
      RCLCPP_WARN(get_logger(), "/get_goal: 当前无有效目标");
      return;
    }
    const auto age = std::chrono::steady_clock::now() - last_seen;
    if (std::chrono::duration<double>(age).count() > kGoalMaxAge) {
      RCLCPP_WARN(get_logger(), "/get_goal: 目标已过期");
      return;
    }

    double base[3];
    if (!pixel_to_base(tracked.cx, tracked.cy, tracked.diameter(), base)) {
      RCLCPP_WARN(get_logger(), "/get_goal: 3D 解算失败 (handeye=%d)", has_handeye_);
      return;
    }
    response->goal.x = base[0];
    response->goal.y = base[1];
    response->goal.z = base[2];
    response->success = true;
    RCLCPP_INFO(get_logger(), "/get_goal: (%.1f, %.1f, %.1f) cm",
      base[0] * 100.0, base[1] * 100.0, base[2] * 100.0);
  }

  // ── 参数 ──
  float conf_thres_ = 0.5f;
  float nms_thres_ = 0.45f;
  double ball_diameter_ = 0.041;
  double diameter_scale_ = 1.0;

  // ── 标定 ──
  cv::Mat K_;
  cv::Mat distortion_;
  double fx_ = 0.0, fy_ = 0.0, cx0_ = 0.0, cy0_ = 0.0, f_eq_ = 0.0;
  bool has_handeye_ = false;
  double R_cam2link4_[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double t_cam2link4_[3] = {0, 0, 0};

  // ── 关节角 ──
  bool joint_received_ = false;
  bool show_window_ = false;
  rclcpp::TimerBase::SharedPtr display_timer_;
  std::mutex vis_mtx_;
  cv::Mat latest_vis_;
  bool has_vis_ = false;
  double view_fps_ = 0.0;
  // 最近一次解算出的基座系坐标 (m), 仅用于窗口叠加显示
  std::mutex base_mtx_;
  double last_base_[3] = {0, 0, 0};
  bool has_base_ = false;
  std::chrono::steady_clock::time_point last_base_time_{};
  std::chrono::steady_clock::time_point last_proc_{};
  std::chrono::steady_clock::time_point joint_last_seen_{};
  std::vector<double> angles_{0, 0, 0, 0, 0};

  // ── 锁定状态 ──
  bool has_tracked_ = false;
  Detection tracked_;
  std::chrono::steady_clock::time_point tracked_last_seen_{};

  // ── 线程 ──
  std::thread worker_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::mutex state_mtx_;  // 保护 tracked_ / angles_ (推理线程与回调线程共享)
  cv::Mat latest_frame_;
  bool has_frame_ = false;
  bool stop_ = false;
  bool shape_logged_ = false;

  ncnn::Net net_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<arm_msg::msg::ArmJointAngles>::SharedPtr joint_sub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pixel_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr balls_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pos_pub_;
  rclcpp::Service<target_msg::srv::GetGoal>::SharedPtr goal_srv_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<YoloDetectorNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
