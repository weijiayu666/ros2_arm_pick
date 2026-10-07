"""
HSV 校准工具 — 从 /image_raw 话题接收图像，手动调参后保存到 hsv_params.yaml

用法:
  ros2 run vision_pkg hsv_calibrator

操作:
  拖动滑块调整 HSV + 腐蚀膨胀 + 最小面积
  按 's' 保存到 hsv_params.yaml
  按 'q' 退出
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
import numpy as np
import yaml
import os
import math


# 默认参数
DEFAULT_PARAMS = {
    'h_min': 0,  'h_max': 20,
    's_min': 152, 's_max': 255,
    'v_min': 172, 'v_max': 255,
    'erode_iter': 0,
    'dilate_iter': 0,
    'min_area': 1000,
    'circ_min': 0.60,
    'fit_min': 0.70,
}

# ── 形状过滤阈值: 圆形度/贴圆比例下限由滑块调参并存入 hsv_params.yaml ──
INLIER_TOL = 0.20        # 贴圆容差: 点到拟合圆半径的允许偏差 (半径的 20%)
MIN_VERTICES = 0         # 多边形逼近最小顶点数: 方块=4, 圆/椭圆≈8~16
CLOSE_ITER = 1           # 闭运算迭代次数: 先膨胀后腐蚀, 填球 mask 小缺口/裂缝
# MIN_PEAK_RADIUS = 8.0    # 峰值最小半径(px): 距离变换峰值低于此值视为噪点, 不当球心 (堆叠检测已禁用)

# 保存路径: 用户目录 (不受重新编译/删除 install 影响); 首次运行从包内 yaml 迁移
USER_CFG_DIR = os.path.join(os.path.expanduser('~'), '.config', 'vision_pkg')
SAVE_PATH = os.path.join(USER_CFG_DIR, 'hsv_params.yaml')
PKG_PARAMS_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'hsv_params.yaml')


def load_params():
    """加载已有参数: 用户配置 > 包内 yaml > 默认值"""
    for path in (SAVE_PATH, PKG_PARAMS_PATH):
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
                if data:
                    return {**DEFAULT_PARAMS, **data}
    return DEFAULT_PARAMS.copy()


def save_params(params):
    """保存参数到 YAML (用户目录)"""
    os.makedirs(USER_CFG_DIR, exist_ok=True)
    with open(SAVE_PATH, 'w') as f:
        yaml.dump(params, f, default_flow_style=False)
    print(f"\n参数已保存到: {SAVE_PATH}")
    print(f"  HSV: H({params['h_min']}-{params['h_max']}) "
          f"S({params['s_min']}-{params['s_max']}) "
          f"V({params['v_min']}-{params['v_max']})")
    print(f"  腐蚀: {params['erode_iter']}  膨胀: {params['dilate_iter']}  "
          f"最小面积: {params['min_area']} px")
    print(f"  圆形度下限: {params['circ_min']:.2f}  贴圆比例下限: {params['fit_min']:.2f}")


class HsvCalibrator(Node):
    def __init__(self):
        super().__init__('hsv_calibrator')
        self.bridge = CvBridge()
        self.latest_frame = None
        self.saved = False
        self._quit = False

        # 订阅 /image_raw 话题 (best_effort 与 opencv_camera_node 发布端匹配)
        self.sub = self.create_subscription(
            Image, '/image_raw', self.image_callback,
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ))

        # 加载历史参数
        params = load_params()

        # 创建 GUI
        cv2.namedWindow("Parameters")
        cv2.resizeWindow("Parameters", 640, 380)

        cv2.createTrackbar("Hue Min",    "Parameters", params['h_min'],  179, self._empty)
        cv2.createTrackbar("Hue Max",    "Parameters", params['h_max'],  179, self._empty)
        cv2.createTrackbar("Sat Min",    "Parameters", params['s_min'],  255, self._empty)
        cv2.createTrackbar("Sat Max",    "Parameters", params['s_max'],  255, self._empty)
        cv2.createTrackbar("Val Min",    "Parameters", params['v_min'],  255, self._empty)
        cv2.createTrackbar("Val Max",    "Parameters", params['v_max'],  255, self._empty)
        cv2.createTrackbar("Erode Iter", "Parameters", params['erode_iter'], 10, self._empty)
        cv2.createTrackbar("Dilate Iter","Parameters", params['dilate_iter'], 10, self._empty)
        cv2.createTrackbar("Min Area",   "Parameters", params['min_area'], 20000, self._empty)
        cv2.createTrackbar("Circ Min %", "Parameters", int(params['circ_min'] * 100), 100, self._empty)
        cv2.createTrackbar("Fit Min %", "Parameters", int(params['fit_min'] * 100), 100, self._empty)

        self.get_logger().info(f'HSV 校准工具已启动，参数文件: {SAVE_PATH}')
        self.get_logger().info('按 s 保存，按 q 退出')

        # 定时器驱动 GUI 更新 (30Hz)
        self.timer = self.create_timer(1.0 / 30.0, self._update_gui)

    @staticmethod
    def _empty(_):
        pass

    # ── 形状判定 (与 ball_detector_node.py 一致) ──

    @staticmethod
    def _circularity(cnt):
        """圆形度: 4π*Area/Perimeter², 1=完美圆, 越接近 0 越不像圆"""
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            return 0.0
        return 4.0 * math.pi * area / (peri * peri)

    @staticmethod
    def _fit_circle(pts):
        """最小二乘圆拟合 (Kasa): x²+y² = 2a·x + 2b·y + c → 线性求解圆心/半径。
        圆穿过轮廓主体, 比 minEnclosingCircle(外接) 对锯齿/噪声/边缘凹口更鲁棒。"""
        x, y = pts[:, 0], pts[:, 1]
        A = np.c_[2 * x, 2 * y, np.ones_like(x)]
        b = x * x + y * y
        (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
        return a, bb, math.sqrt(c + a * a + bb * bb)

    def _circle_inlier_ratio(self, cnt):
        """圆拟合贴圆比例: 轮廓点到拟合圆的径向偏差小于容差的点占比。
        球(即使边缘反光挖缺)剩余弧上的点都贴圆 → 比例高;
        方块/长条大部分点偏离圆 → 比例低。对反光挖边更鲁棒。"""
        if len(cnt) < 5:
            return 0.0
        pts = cnt.reshape(-1, 2).astype(np.float64)
        cx, cy, r = self._fit_circle(pts)
        if r <= 0:
            return 0.0
        dist = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        return float(np.mean(np.abs(dist - r) < r * INLIER_TOL))

    @staticmethod
    def _vertex_count(cnt):
        """多边形逼近顶点数: 方块→4(有棱角), 三角→3, 圆/椭圆→8~16(平滑)"""
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            return 0
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        return len(approx)

    # ── 堆叠检测已禁用 (逻辑尚未与形状判定打通, 需要时再启用) ──
    # @staticmethod
    # def _detect_ball_peaks(mask):
    #     """距离变换 + 局部峰值检测: 把堆叠/重叠的球分割成多个球心。
    #     峰值变换原理: 前景每个像素的值 = 到最近背景的距离, 球心处距离最大(峰值);
    #     多个堆叠球对应多个局部峰值, 每个峰值 = 一个球心, 峰值距离值 = 球半径(内切圆)。
    #     返回: ([(cx, cy, radius), ...] 按半径降序, dist 距离变换图(供可视化, 空则 None))
    #     """
    #     if cv2.countNonZero(mask) == 0:
    #         return [], None
    #
    #     dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    #
    #     # 局部极大值点: 距离值 >= 3x3 邻域所有值 (用 dilate 实现), 且在前景内
    #     local_max = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    #     peak_mask = np.uint8((dist == local_max) & (mask > 0))
    #
    #     # 连通域: 每个平顶峰值取一个代表点(重心), 避免同一球心检出多个相邻峰值
    #     n, _, _, centroids = cv2.connectedComponentsWithStats(peak_mask, 8)
    #
    #     peaks = []
    #     for i in range(1, n):  # 跳过背景 0
    #         cx, cy = centroids[i]
    #         yi = int(np.clip(round(cy), 0, dist.shape[0] - 1))
    #         xi = int(np.clip(round(cx), 0, dist.shape[1] - 1))
    #         r = float(dist[yi, xi])
    #         if r < MIN_PEAK_RADIUS:
    #             continue
    #         peaks.append((float(cx), float(cy), r))
    #
    #     peaks.sort(key=lambda p: p[2], reverse=True)  # 近→远
    #
    #     # 抑制过近的重复峰值 (相邻球心重叠时只保留较大者)
    #     merged = []
    #     for cx, cy, r in peaks:
    #         if any(math.hypot(cx - mx, cy - my) < max(r, mr) * 0.6 for mx, my, mr in merged):
    #             continue
    #         merged.append((cx, cy, r))
    #
    #     return merged, dist

    def _is_ball_like(self, cnt, circ_min, inlier_min):
        """形状过滤: 圆拟合贴圆比例(主, 抗反光挖边) + 圆形度(辅, 滤长条) + 顶点数"""
        return (self._circle_inlier_ratio(cnt) >= inlier_min and
                self._circularity(cnt) >= circ_min and
                self._vertex_count(cnt) >= MIN_VERTICES)

    def image_callback(self, msg: Image):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'图像转换失败: {e}')

    def _update_gui(self):
        if self.latest_frame is None:
            return

        if self._quit:
            cv2.destroyAllWindows()
            raise SystemExit

        frame = self.latest_frame.copy()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        h_min = cv2.getTrackbarPos("Hue Min", "Parameters")
        h_max = cv2.getTrackbarPos("Hue Max", "Parameters")
        s_min = cv2.getTrackbarPos("Sat Min", "Parameters")
        s_max = cv2.getTrackbarPos("Sat Max", "Parameters")
        v_min = cv2.getTrackbarPos("Val Min", "Parameters")
        v_max = cv2.getTrackbarPos("Val Max", "Parameters")
        erode_iter = cv2.getTrackbarPos("Erode Iter", "Parameters")
        dilate_iter = cv2.getTrackbarPos("Dilate Iter", "Parameters")
        min_area = cv2.getTrackbarPos("Min Area", "Parameters")
        circ_min = cv2.getTrackbarPos("Circ Min %", "Parameters") / 100.0
        inlier_min = cv2.getTrackbarPos("Fit Min %", "Parameters") / 100.0

        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones((5, 5), np.uint8)
        if erode_iter > 0:
            mask = cv2.erode(mask, kernel, iterations=erode_iter)
        if dilate_iter > 0:
            mask = cv2.dilate(mask, kernel, iterations=dilate_iter)

        # ── 形状识别 + 标注 ──
        # 1) 闭运算: 先膨胀后腐蚀, 填球 mask 的小缺口/裂缝 (球面反光导致分割缺块)
        if CLOSE_ITER > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=CLOSE_ITER)

        # 2) 取外轮廓再填实: 球面反光造成的内部空洞被填平, 轮廓不被空洞打断
        display = frame.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(mask_filled, contours, -1, 255, cv2.FILLED)

        # 3) (堆叠检测已禁用) 距离变换 + 峰值检测
        # peaks, dist = self._detect_ball_peaks(mask_filled)
        # for pi, (px, py, pr) in enumerate(peaks):
        #     cv2.circle(display, (int(px), int(py)), int(pr), (0, 255, 255), 2)
        #     cv2.circle(display, (int(px), int(py)), 4, (0, 255, 255), cv2.FILLED)
        #     cv2.putText(display, f"P{pi+1}", (int(px) - 10, int(py) - int(pr) - 6),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 4) 在填实后的 mask 上重新取轮廓, 逐个做形状判定并标注
        contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area <= min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            circ = self._circularity(cnt)
            inlier = self._circle_inlier_ratio(cnt)
            vtx = self._vertex_count(cnt)
            is_ball = self._is_ball_like(cnt, circ_min, inlier_min)

            if is_ball:
                # 球: 绿色 + 最小外接圆 (最小外接圆对边缘反光缺口鲁棒, 会自动补全缺边)
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                cv2.circle(display, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
                cv2.circle(display, (int(cx), int(cy)), 5, (0, 0, 255), cv2.FILLED)
                cv2.putText(display, "BALL", (int(cx) - 25, int(cy) - int(r) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # 非球: 蓝色轮廓
                cv2.drawContours(display, [cnt], -1, (255, 0, 0), 2)
                cv2.putText(display, "NOT BALL", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # 形状特征值: 面积/圆形度/贴圆比例/顶点数, 用于判断阈值是否合适
            cv2.putText(display, f"A:{area:.0f} C:{circ:.2f} I:{inlier:.2f} V:{vtx}",
                        (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # 状态栏
        status = "SAVED" if self.saved else "Press 's' to save, 'q' to quit"
        color = (0, 255, 0) if self.saved else (0, 255, 255)
        cv2.rectangle(display, (0, 0), (display.shape[1], 30), (50, 50, 50), -1)
        cv2.putText(display, status, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        cv2.imshow("Mask (filled)", mask_filled)
        # (堆叠检测已禁用) 距离变换可视化窗口
        # if dist is not None:
        #     dist_vis = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        #     cv2.imshow("Distance Transform", dist_vis)
        cv2.imshow("Result", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            params = {
                'h_min': h_min, 'h_max': h_max,
                's_min': s_min, 's_max': s_max,
                'v_min': v_min, 'v_max': v_max,
                'erode_iter': erode_iter,
                'dilate_iter': dilate_iter,
                'min_area': min_area,
                'circ_min': circ_min,
                'fit_min': inlier_min,
            }
            save_params(params)
            self.saved = True

        elif key == ord('q'):
            if not self.saved:
                params = {
                    'h_min': h_min, 'h_max': h_max,
                    's_min': s_min, 's_max': s_max,
                    'v_min': v_min, 'v_max': v_max,
                    'erode_iter': erode_iter,
                    'dilate_iter': dilate_iter,
                    'min_area': min_area,
                    'circ_min': circ_min,
                    'fit_min': inlier_min,
                }
                save_params(params)
            self._quit = True


def main():
    rclpy.init()
    node = HsvCalibrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        print("校准完成")


if __name__ == '__main__':
    main()