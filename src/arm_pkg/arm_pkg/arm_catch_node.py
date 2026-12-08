"""
自动抓取节点 — 与 ball_locator.py 流程一致:

  检测到球 → 像素居中 → /get_goal → IK → /cmd_angles → 舵机

全程自动, 无需手动触发。
"""
import rclpy
from rclpy.node import Node
from target_msg.srv import GetGoal
from arm_msg.msg import ArmJointAngles
from std_msgs.msg import Float32MultiArray, String, Bool, Float32
from arm_pkg.ik_solver import solve_ik_analytic
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import math
import time

# 蜂鸣器 (结束标志), 非树莓派环境时禁用
try:
    import RPi.GPIO as GPIO
    _HAS_GPIO = True
except Exception:
    _HAS_GPIO = False


# 工作空间 (米) - 半球形约束 (抓高处物体)
# 机械臂实测: 竖直最高 41cm, 水平前伸最远 34cm, joint1 高 5.6cm
WORKSPACE = {
    'r_max': 0.30,      # 水平径向距离上限 (前伸 34cm 留 4cm 余量)
    'z_center': 0.056,  # joint1 高度 (半球球心, base_link 上方 5.6cm)
    'reach': 0.34,      # 臂长半径 (水平最远 34cm)
    'z_min': -0.11,     # 高度下限 (机械臂最低可达约 -11cm)
    'z_max': 0.38,      # 抓高处物体: 高度上限 (竖直最高 41cm 留 3cm 余量)
}

# 关节限位 (度)
ANGLE_LIMITS_DEG = [180.0, 135.0, 135.0, 135.0, 135.0]

# 居中像素阈值 (px)
CENTER_THRESHOLD = 50

# 居中调整间隔 (秒) - 连续追踪, 类似 OpenMV 跟随示例的 50ms 间隔
CENTER_INTERVAL = 0.1
# 检测链路延迟余量 (s): /ball_pixel 的到达时间比曝光晚约 0.2~0.3s (推理耗时),
# 只加 0.08s 会把"运动中途拍的帧"当成停稳帧 → 这里按链路延迟整体后移
DETECT_LATENCY_MARGIN = 0.25

# 居中步进增益 (像素误差 → 角度步长, °/px)
CENTER_GAIN = 0.08

# 居中步进上限 (防止单次过冲)
CENTER_STEP_MAX = 25.0

# 居中步进下限 (防止过小无效移动)
CENTER_STEP_MIN = 4.0

# 两次抓取间冷却 (秒)
CATCH_COOLDOWN = 2.0

# 放置位姿: 关节0-4 (度)
PLACE_ANGLES = [0.0, 20.0, -30.0, 60.0, 0.0]

# 归位位姿: 关节0-4 (度)
RESET_ANGLES = [0.0, 0.0, -3.0, -91.0, 0.0]

# 夹爪动作等待时间 (秒)
GRIPPER_CATCH_WAIT = 1.0   # 夹爪夹紧
GRIPPER_OPEN_WAIT  = 1.0   # 夹爪释放

# 居中确认: 首次判定居中后等待此时间, 再取新帧二次确认
CENTER_CONFIRM_WAIT = 1.2

# 居中确认期间球丢失超时: 超过此时间仍无球则回 IDLE (进而触发扫描)
CONFIRM_LOST_TIMEOUT = 2.0

# 居中追踪期间球丢失超时: 超过此时间仍无球则回 IDLE (进而触发扫描)
CENTERING_LOST_TIMEOUT = 2.0

# 抓取前距离解算: 只接受停稳之后的新帧, 避免用运动中(模糊/抖动)的直径算深度
GRASP_FRAME_MAX_AGE = 0.5   # 停稳后检测帧的有效期 (s), 与检测节点目标准入一致
GRASP_FRAME_TIMEOUT = 1.5   # 等待停稳后新帧的最长时间 (s), 超时放弃本次抓取

# 运动时间 (毫秒) - 发送给下位机, 固件保证在此时间内完成运动
MOTION_CENTER = 500    # 居中调整: 快速
MOTION_SOLVE  = 1500   # IK求解后移动: 中速
MOTION_PLACE  = 2000   # 归位: 慢速平滑
MOTION_RESET  = 2000   # 归位: 慢速平滑

# 腕部(轴5/joint5, index4)左右转 90°: 抓取合爪后执行, 从当前位→-90°→+90°→0°(绝对角度)
SHAKE_ANGLES = [-90.0, 90.0, 0.0]
MOTION_SHAKE = 500  # 轴5 单次转动运动时间 (ms)

# 扫描参数 (光栅扫描找球): 走一步 → 停稳 → 等一帧新检测 → 判定有无目标 → 下一步
SWEEP_STEP_DEG = 5.0       # 扫描步进 (°): 需小于球在画面中的视角, 避免两次检测之间跨过目标
SWEEP_SETTLE = 0.30        # 步进后稳定时间 (s): 等机械臂停稳后再采信检测
SWEEP_DETECT_WAIT = 0.45   # 稳定后等待一帧新检测的最长时间 (s), 超时按"无目标"继续
SWEEP_MOVE_MS = 250        # 单步电机运动时间 (ms)
SWEEP_LINE_MOVE_MS = 600   # 换扫描线时大角度姿态的运动时间 (ms)
SWEEP_MIN = -90.0
SWEEP_MAX = 90.0

# 光栅扫描线: (0轴起始角度, 关节2角度), 依次扫描 4 条线找球
# 第1趟 0轴-90→+90 关节2=-25°; 第2趟 0轴+90→-90 关节2=-3°
# 第3趟 0轴-90→+90 关节2=20°; 第4趟 0轴+90→-90 关节2=50°
RASTER_LINES = [
    (-90.0, -25.0),
    (90.0,  -3.0),
    (-90.0, 20.0),
    (90.0,  50.0),
]

# 无效目标(工作范围外等无法调整)恢复扫描后短暂忽略球检测 (秒): 让机械臂转过该目标
INVALID_RESUME_IGNORE = 3.0

# 光栅扫描 4 条线都无结果 → 底盘倒退距离 (米)
FINISH_BACK_OFF = 0.20

# 等待底盘倒退完成的超时 (秒): 超过此时间即使底盘未响应也鸣响结束
FINISH_TIMEOUT = 5.0

# 蜂鸣器 (系统工作结束标志)
BEEP_PIN = 21
BEEP_TIMES = 3
BEEP_ON_S = 0.2   # 每次鸣响时长 (s)
BEEP_OFF_S = 0.2  # 每次鸣响间隔 (s)

# 底盘调整期间跟踪 (方案A): 0轴+2轴微调, 保持球在画面中间
# 增益需匹配底盘转弯角速度 (MAX_ANGULAR=0.5rad/s≈28.6°/s): 偏移30px时跟踪角速度≈30°/s
TRACK_GAIN = 0.12       # 跟踪增益 (°/px)
TRACK_THRESHOLD = 20    # 跟踪死区 (px), 比居中阈值更小, 转弯时更早响应
TRACK_DAMP = 0.7        # 阻尼: 每帧只补偿 70% 偏差, 抑制过冲
TRACK_STEP_MAX = 8.0    # 单帧最大步长 (°), 防止画面边缘一次甩太多

# 跟踪中球丢失且底盘仍忙的超时 (秒): 超过视为 busy 标志失效, 忽略它回 IDLE 自恢复
# (底盘丢球后 1.5s 内就会停车确认, 3s 仍忙说明标志异常, 不能让整机一直等)
TRACKING_LOST_TIMEOUT = 3.0

# 球太近判定: 像素面积超过此值视为面积过大(太近), 请求底盘后退 (35000px^2 ≈ 直径211px)
TOO_CLOSE_AREA = 35000.0

# 后退请求冷却 (秒): 防止底盘桥接未就绪时每 0.5s 反复刷请求
BACK_OFF_COOLDOWN = 2.0

# 后退后面积未明显下降 → 判定为大面积干扰(非近处4cm小球), 忽略并转开扫描
BACK_OFF_DROP_RATIO = 0.7

# 后退后的宽限期 (秒): 这段时间内即使球暂时不可见也不触发扫描
BACK_OFF_GRACE = 1.5

class ArmCatchNode(Node):
    def __init__(self):
        super().__init__('arm_catch_node')

        # 当前关节角 (弧度)
        self.current_angles = [0.0] * 6

        # 状态
        self._ball_data = None        # (cx, cy, arrival_time) 原子更新, 避免读写竞态
        self._ball_area_px = 0.0      # 最新球的像素面积 (用于判定面积过大/太近)
        self._last_ball_seen_time = 0.0  # 最后一次检测到球的时间 (用于球丢失超时)
        self._pixel_received = False  # 球检测节点是否已就绪 (收到过 /ball_pixel, 含无球哨兵)
        self._pixel_msg_time = 0.0    # 最近一条 /ball_pixel 的接收时间 (含哨兵), 扫描时判断新帧
        self._grasp_settle_time = 0.0  # 抓取解算允许的最早检测帧时间 (停稳确认帧)
        self._solve_wait_start = 0.0   # 进入求解后等待停稳新帧的起始时间
        self._joint_received = False  # 机械臂节点是否已就绪 (收到过 /joint_msg)
        self._center_attempts = 0
        self._state = 'RESETTING'    # 启动先归位, 确保 q4=-91° 与软件角度同步 (修复手眼变换 q4=0° 坐标错)
        self._last_adjust = 0.0
        self._last_catch = 0.0       # 上次抓取完成时间
        self._motor_deadline = 0.0   # 电机运动完成时间, 此前的帧都是运动中途的
        self._state_start_time = time.time()  # 进入当前状态的时间 (启动即进入归位, 立即计时)
        self._cmd_sent = False       # 当前阶段指令是否已发送
        self._shake_step = 0         # 轴5(joint5, index4) 左右转 90° 当前步骤索引
        self._ik_busy = False        # IK 计算中, 防止状态机重入
        self._manual_move = False    # 手动目标模式: 只移动到目标位, 不抓取
        self._last_back_off = 0.0    # 上次请求后退时间 (防抖)
        self._last_back_off_area = None  # 上次后退前的球面积, 用于后退后判定是否大面积干扰

        # 底盘协作
        self._chassis_busy = False
        self._busy_stale = False     # busy 超时未清除 → 忽略该标志, 不再卡在 TRACKING
        self._tracking_lost_since = 0.0  # 跟踪中开始丢失球的时间 (0=当前可见)
        self._track_base = None      # 跟踪基准角(上次实际下发值), 避免 2Hz 回读滞后造成重复叠加/过冲
        self._ik_failed = False      # 上次 IK 是否失败, 用于触发扫描
        self._last_target = None       # 上次 IK 失败的目标坐标 (base_link)
        self.status_pub = self.create_publisher(String, '/arm_status', 10)
        self.fail_target_pub = self.create_publisher(
            Float32MultiArray, '/ik_fail_target', 10)
        self.back_off_pub = self.create_publisher(Bool, '/back_off', 10)
        self.back_off_dist_pub = self.create_publisher(
            Float32, '/back_off_dist', 10)
        self.chassis_busy_sub = self.create_subscription(
            Bool, '/chassis_busy', self._chassis_busy_cb, 10)

        # /get_goal 服务客户端 (复用, 避免每次求解都重建)
        self.goal_client = self.create_client(GetGoal, '/get_goal')

        # 扫描状态 (光栅扫描)
        self._sweep_angle = 0.0      # 当前 0 轴角度
        self._sweep_dir = 1          # 当前扫描方向
        self._sweep_last_step = 0.0  # 上次步进时间
        self._sweep_base_angles = [0.0, 0.0, -3.0, -91.0, 0.0]  # 扫描时其他关节的基准角度 (关节2 由扫描线决定)
        self._sweep_line = 0         # 当前扫描线索引 (0~3)
        self._sweep_target = 0.0     # 当前扫描线的 0 轴目标角度
        self._sweep_joint2 = 0.0     # 当前扫描线的关节 2 角度
        self._sweep_ignore_until = 0.0  # 恢复扫描后短暂忽略球检测(让机械臂离开无效目标)
        self._idle_no_ball_time = 0.0  # IDLE 中无球计时

        # 结束流程 (扫描失败 → 归位+倒退 → 蜂鸣)
        self._finish_start_time = 0.0   # 进入结束流程的时间
        self._finish_busy_seen = False  # 是否观察到过底盘在倒退

        # IK 线程池: 并行跑两条策略
        self._ik_executor = ThreadPoolExecutor(max_workers=2)

        # 订阅像素坐标 (供居中伺服)
        self.pixel_sub = self.create_subscription(
            Float32MultiArray, '/ball_pixel', self.pixel_callback, 10)

        # 订阅手动目标 (厘米, base_link 坐标): 直接移动到目标位, 不抓取
        self.manual_target_sub = self.create_subscription(
            Float32MultiArray, '/manual_target', self._manual_target_cb, 10)

        # 订阅关节角
        self.joint_sub = self.create_subscription(
            ArmJointAngles, '/joint_msg', self.joint_callback, 10)

        # 发布命令
        self.cmd_pub = self.create_publisher(ArmJointAngles, '/cmd_angles', 10)

        # 发布夹爪命令 (catch / release)
        self.gripper_pub = self.create_publisher(String, '/gripper_cmd', 10)

        # 定时器: 驱动居中 → IK 状态机
        self.timer = self.create_timer(0.5, self.state_machine_callback)

        # 蜂鸣器 (系统工作结束标志)
        self._beep_ok = False
        if _HAS_GPIO:
            try:
                GPIO.setmode(GPIO.BCM)
                GPIO.setwarnings(False)
                GPIO.setup(BEEP_PIN, GPIO.OUT, initial=0)
                self._beep_ok = True
            except Exception as e:
                self.get_logger().warn(f'蜂鸣器初始化失败: {e}')

        self.get_logger().info('Arm catch node started (auto mode). Waiting for ball...')

    def joint_callback(self, msg: ArmJointAngles):
        self._joint_received = True
        self.current_angles = list(msg.angles[:6])

    def pixel_callback(self, msg: Float32MultiArray):
        self._pixel_received = True
        self._pixel_msg_time = time.time()
        if len(msg.data) >= 2:
            cx = msg.data[0]
            cy = msg.data[1]
            if cx < 0 or cy < 0:
                self._ball_data = None  # 无球哨兵: 检测节点就绪但当前无球
                self._ball_area_px = 0.0
                self._last_back_off_area = None
            else:
                self._ball_data = (cx, cy, time.time())  # 原子写入
                self._last_ball_seen_time = time.time()
                diam = msg.data[2] if len(msg.data) >= 3 else 0.0
                self._ball_area_px = math.pi * (diam ** 2) / 4.0

    def _chassis_busy_cb(self, msg: Bool):
        """底盘忙状态回调"""
        self._chassis_busy = msg.data
        if not msg.data:
            # 底盘空闲: 清除失效标志, 恢复正常协作
            self._busy_stale = False
            self._tracking_lost_since = 0.0

    def _publish_status(self):
        """发布当前状态到 /arm_status"""
        msg = String()
        msg.data = self._state
        self.status_pub.publish(msg)

    def _in_workspace(self, x, y, z):
        """半球形工作空间检查: 水平径向约束 + z 随 r 收缩"""
        r = math.sqrt(x * x + y * y)
        if r > WORKSPACE['r_max']:
            return False
        reach = math.sqrt(max(0.0, WORKSPACE['reach'] ** 2 - r * r))
        z_geom_min = WORKSPACE['z_center'] - reach
        z_geom_max = WORKSPACE['z_center'] + reach
        z_lo = max(WORKSPACE['z_min'], z_geom_min)
        z_hi = min(WORKSPACE['z_max'], z_geom_max)
        return z_lo <= z <= z_hi

    def _fail(self, reason: str):
        """统一的失败处理: 回到 IDLE + 通知底盘桥接"""
        self._state = 'IDLE'
        self._last_catch = time.time()
        self._ik_failed = True   # 标记 IK 失败, 触发扫描
        self._publish_status()
        # 发布失败目标坐标, 供底盘桥接使用
        if self._last_target is not None:
            msg = Float32MultiArray()
            msg.data = [float(self._last_target[0]), float(self._last_target[1]), float(self._last_target[2])]
            self.fail_target_pub.publish(msg)
        self.get_logger().warn(f'机械臂失败: {reason}')

    # ── 状态机 ──

    def state_machine_callback(self):
        """定时器驱动状态机"""
        if self._state == 'IDLE':
            self._check_auto_start()
        elif self._state == 'CENTERING':
            self._do_centering()
        elif self._state == 'CENTERING_CONFIRM':
            self._do_centering_confirm()
        elif self._state == 'SOLVING':
            self._do_solving()
        elif self._state == 'GRASPING':
            self._do_grasping()
        elif self._state == 'GRASPING_WAIT':
            self._do_grasping_wait()
        elif self._state == 'SHAKING':
            self._do_shaking()
        elif self._state == 'PLACING':
            self._do_placing()
        elif self._state == 'OPENING':
            self._do_opening()
        elif self._state == 'RESETTING':
            self._do_resetting()
        elif self._state == 'SWEEPING':
            self._do_sweeping()
        elif self._state == 'TRACKING':
            self._do_tracking()
        elif self._state == 'MANUAL_MOVE':
            self._do_manual_move()
        elif self._state == 'FINISHING':
            self._do_finishing()
        elif self._state == 'FINISHED':
            pass  # 系统工作结束, 不再做任何动作

        # 每次状态机触发时发布当前状态, 供底盘桥接监控
        self._publish_status()

    def _check_auto_start(self):
        """IDLE 时检测到球 → 开始抓取; 上次 IK 失败且球丢失 → 扫描找球"""
        # 底盘正在移动 → 双轴跟踪保持球居中 (方案A)
        # _busy_stale=True 表示 busy 超时未清除, 忽略它继续走后面的正常流程, 避免整机卡死
        if self._chassis_busy and not self._busy_stale:
            # 关节角未就绪时 current_angles 仍是 [0]*6, 不能跟踪, 等待 arm_joint_node 反馈
            if not self._joint_received:
                self.get_logger().warn(
                    '底盘移动中, 但机械臂关节角未就绪(未收到 /joint_msg), 暂不跟踪',
                    throttle_duration_sec=2.0)
                return
            self._state = 'TRACKING'
            self._tracking_lost_since = 0.0  # 重新开始计时
            self._motor_deadline = 0.0  # 允许立即使用最新帧
            return

        # IK 计算中, 不重复触发
        if self._ik_busy:
            return

        # 冷却期
        if time.time() - self._last_catch < CATCH_COOLDOWN:
            return

        # 检测到球 → 先判断是否太近(面积过大), 太近则请求底盘后退
        if self._ball_data is not None:
            # 关节角未就绪时 current_angles 仍是 [0]*6, 不能居中, 等待 arm_joint_node 反馈
            if not self._joint_received:
                self.get_logger().warn(
                    '检测到球, 但机械臂关节角未就绪(未收到 /joint_msg), 暂不居中',
                    throttle_duration_sec=2.0)
                return
            if self._ball_area_px > TOO_CLOSE_AREA:
                # 球可见, 只是太近: 清掉 IK 失败标志, 避免后退后球暂时离开视野时
                # 被误判为"IK失败且球丢失"而立即扫描
                self._ik_failed = False
                self._idle_no_ball_time = 0.0  # 后退后重新计无球超时
                self._request_back_off()
                return
            self._last_back_off_area = None  # 面积正常, 清除后退对比历史
            self._ik_failed = False  # 清除失败标志
            self._idle_no_ball_time = 0.0
            self._state = 'CENTERING'
            self._center_attempts = 0
            self._center_ang0 = math.degrees(self.current_angles[0])
            self._center_ang2 = math.degrees(self.current_angles[2])
            self.get_logger().info('=== 检测到球, 自动开始抓取 ===')
            return

        # 上次 IK 失败
        if self._ik_failed:
            if self._chassis_busy:
                return  # 底盘正在调整, 等待
            # 刚后退过: 给底盘停稳和球重新进入视野留时间, 不要立刻扫描
            if time.time() - self._last_back_off < BACK_OFF_GRACE:
                return
            # 底盘已完成, 球仍不可见 → 0轴扫描找球
            self._enter_sweeping('IK 失败, 底盘调整完成')
            return

        # 无球超时 → 自动扫描 (等机械臂 + 球检测节点都就绪后才开始计时)
        if not (self._pixel_received and self._joint_received):
            return
        if self._idle_no_ball_time == 0.0:
            self._idle_no_ball_time = time.time()
        elif time.time() - self._idle_no_ball_time > 5.0:
            self._enter_sweeping('无球超时')

    def _request_back_off(self):
        """球太近(面积过大): 请求底盘后退, 拉开距离; 后退后面积未降则判定为大面积干扰"""
        now = time.time()
        if now - self._last_back_off < BACK_OFF_COOLDOWN:
            return  # 防抖: 等待上一轮后退执行完

        # 上一次后退后面积仍未明显下降 → 大面积干扰(非近处4cm小球), 忽略并转开扫描
        if self._last_back_off_area is not None and \
                self._ball_area_px >= self._last_back_off_area * BACK_OFF_DROP_RATIO:
            self.get_logger().warn(
                f'=== 后退后面积未下降 ({self._last_back_off_area:.0f} -> '
                f'{self._ball_area_px:.0f}px^2), 判定为大面积干扰, 转开扫描找球 ===')
            self._last_back_off_area = None
            self._enter_sweeping('大面积干扰')
            # 短暂忽略球检测, 让机械臂先转过该干扰, 避免扫描立即又锁定同一目标
            self._sweep_ignore_until = time.time() + INVALID_RESUME_IGNORE
            return

        self._last_back_off_area = self._ball_area_px
        self._last_back_off = now
        self.get_logger().info(
            f'=== 球面积过大 ({self._ball_area_px:.0f}px^2 > {TOO_CLOSE_AREA:.0f}px^2), '
            f'请求底盘后退 5cm ==='
        )
        msg = Bool()
        msg.data = True
        self.back_off_pub.publish(msg)

    def _enter_sweeping(self, reason: str):
        """进入光栅扫描状态: 4 条扫描线依次扫, 只动 0 轴 + 关节2"""
        self.get_logger().info(f'=== {reason}, 启动光栅扫描找球 ===')
        self._state = 'SWEEPING'
        self._sweep_line = 0
        self._idle_no_ball_time = 0.0
        self._sweep_ignore_until = 0.0  # 清除残留的忽略窗口, 正常扫描立即检测球
        self._sweep_base_angles = [0.0, 0.0, -3.0, -91.0, 0.0]  # 关节2 由扫描线决定
        self._start_sweep_line()

    def _start_sweep_line(self):
        """开始当前扫描线: 设置 0 轴起始/目标角度和关节 2 角度, 并立即发送起始姿态"""
        start_ang, joint2 = RASTER_LINES[self._sweep_line]
        self._sweep_angle = start_ang
        self._sweep_joint2 = joint2
        self._sweep_dir = 1 if start_ang < 0 else -1
        self._sweep_target = SWEEP_MAX if start_ang < 0 else SWEEP_MIN
        self._sweep_last_step = time.time()  # 大角度换线也要先停稳再判定
        self.get_logger().info(
            f'扫描第 {self._sweep_line + 1}/{len(RASTER_LINES)} 条线: '
            f'0轴 {start_ang:.0f}°→{self._sweep_target:.0f}°, 关节2={joint2:.0f}°')
        # 立即发送起始姿态, 让 0轴/关节2 先到位再步进 (否则扫描开始后仍停留归位姿态 0轴=0 关节2=-3)
        ang = list(self._sweep_base_angles)
        ang[0] = self._sweep_angle
        ang[2] = self._sweep_joint2
        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in ang] + [self.current_angles[5]]
        cmd.motion_time_ms = SWEEP_LINE_MOVE_MS
        self.cmd_pub.publish(cmd)

    def _do_centering(self):
        """居中阶段: 连续追踪, 等电机完成+新帧到达后才做下一次调整"""
        data = self._ball_data  # 原子读取, 坐标和时间一定匹配
        if data is None:
            # 球丢失: 超时后回 IDLE 重新判断 (IDLE 无球 3s 会自动扫描)
            if self._last_ball_seen_time > 0.0 and \
                    time.time() - self._last_ball_seen_time > CENTERING_LOST_TIMEOUT:
                self.get_logger().warn('居中阶段球丢失超时, 回到 IDLE')
                self._state = 'IDLE'
                self._motor_deadline = 0.0
            return

        cx, cy, px_time = data

        # 关键: 只用电机运动完成后到达的新帧, 避免运动中途的帧导致过冲
        if px_time < self._motor_deadline:
            return  # 帧是电机运动中途拍的, 等电机停稳后的新帧

        dx = cx - 313.9   # 光心 CX
        dy = cy - 232.6   # 光心 CY

        # 已居中 → 进入确认阶段, 等电机停稳后二次确认
        if abs(dx) <= CENTER_THRESHOLD and abs(dy) <= CENTER_THRESHOLD:
            self.get_logger().info(f'初步居中 (dx={dx:.0f} dy={dy:.0f}px) → 等待 {CENTER_CONFIRM_WAIT}s 二次确认')
            self._state = 'CENTERING_CONFIRM'
            self._state_start_time = time.time()
            return

        # 连续追踪: 从上次指令角度出发, 根据像素偏差实时微调
        if dx < -CENTER_THRESHOLD:
            self._center_ang0 += abs(dx) * CENTER_GAIN * 0.5
        elif dx > CENTER_THRESHOLD:
            self._center_ang0 -= abs(dx) * CENTER_GAIN * 0.5
        if dy < -CENTER_THRESHOLD:
            self._center_ang2 -= abs(dy) * CENTER_GAIN * 0.5
        elif dy > CENTER_THRESHOLD:
            self._center_ang2 += abs(dy) * CENTER_GAIN * 0.5

        # 限位
        self._center_ang0 = max(-120.0, min(120.0, self._center_ang0))
        self._center_ang2 = max(-135.0, min(135.0, self._center_ang2))

        ang = [math.degrees(a) for a in self.current_angles[:5]]
        ang[0] = self._center_ang0
        ang[2] = self._center_ang2

        self._center_attempts += 1
        self.get_logger().info(
            f'追踪 [{self._center_attempts}]: '
            f'dx={dx:.0f} dy={dy:.0f}px → 电机0={ang[0]:+.1f}° 电机2={ang[2]:+.1f}°'
        )

        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in ang] + [self.current_angles[5]]
        cmd.motion_time_ms = int(CENTER_INTERVAL * 1000)  # 运动时间 = 更新间隔
        self.cmd_pub.publish(cmd)

        # 设置截止时间: 电机运动(100ms) + 检测链路延迟余量(约250ms)
        self._motor_deadline = time.time() + CENTER_INTERVAL + DETECT_LATENCY_MARGIN

    def _do_centering_confirm(self):
        """居中确认: 等待电机停稳后取新帧二次确认, 防止过冲误判"""
        elapsed = time.time() - self._state_start_time
        if elapsed < CENTER_CONFIRM_WAIT:
            return  # 等待电机停稳

        data = self._ball_data
        if data is None:
            # 确认期间球丢失: 超时后回 IDLE 重新判断 (IDLE 无球 3s 会自动扫描)
            if elapsed > CENTER_CONFIRM_WAIT + CONFIRM_LOST_TIMEOUT:
                self.get_logger().warn('居中确认期间球丢失, 回到 IDLE')
                self._state = 'IDLE'
                self._motor_deadline = 0.0
            return

        cx, cy, px_time = data
        # 必须是在确认等待期间到达的新帧
        if px_time < self._state_start_time + CENTER_CONFIRM_WAIT * 0.5:
            return  # 帧太旧, 等更新的

        dx = cx - 313.9
        dy = cy - 232.6

        if abs(dx) <= CENTER_THRESHOLD and abs(dy) <= CENTER_THRESHOLD:
            self.get_logger().info(f'✅ 二次确认居中 (dx={dx:.0f} dy={dy:.0f}px) → 请求目标')
            # 记录这张"停稳后"的帧, 抓取距离只允许用不早于它的检测
            self._grasp_settle_time = px_time
            self._solve_wait_start = 0.0
            self._state = 'SOLVING'
        else:
            self.get_logger().info(f'❌ 居中未通过 (dx={dx:.0f} dy={dy:.0f}px) → 继续调整')
            self._state = 'CENTERING'
            self._motor_deadline = 0.0  # 重置, 允许立即调整

    # ── 底盘调整期间跟踪: 0轴+2轴小幅度保持球居中 (方案A) ──

    def _do_tracking(self):
        """底盘移动期间双轴跟踪, 防止球完全移出画面"""
        # 底盘就位 → 退出跟踪, 回到 IDLE 重新判断 (太近则后退, 否则重新居中抓取)
        if not self._chassis_busy:
            self.get_logger().info('底盘就位 → 回到 IDLE 重新判断')
            self._state = 'IDLE'
            self._motor_deadline = 0.0
            self._track_base = None   # 下次跟踪重新以当时的关节角为基准
            return

        data = self._ball_data
        if data is None:
            # 球丢失: 先保持姿态等底盘停; 超过 TRACKING_LOST_TIMEOUT 仍 busy,
            # 说明 busy 标志异常 (正常丢球底盘 1.5s 内就会停车), 忽略它回 IDLE 自恢复
            if self._tracking_lost_since == 0.0:
                self._tracking_lost_since = time.time()
            elif time.time() - self._tracking_lost_since > TRACKING_LOST_TIMEOUT:
                self.get_logger().warn(
                    f'跟踪中球丢失超过 {TRACKING_LOST_TIMEOUT:.0f}s 且底盘仍忙, '
                    f'忽略 busy 标志回 IDLE 自恢复')
                self._busy_stale = True
                self._tracking_lost_since = 0.0
                self._track_base = None
                self._state = 'IDLE'
                self._motor_deadline = 0.0
                self._publish_status()
            return  # 球丢失, 保持当前姿态, 等底盘停

        self._tracking_lost_since = 0.0  # 球可见, 清除丢失计时

        cx, cy, px_time = data
        if px_time < self._motor_deadline:
            return  # 电机运动中途的帧, 忽略

        # 基准用"上次下发的角度"而不是 current_angles:
        # current_angles 来自 2Hz 的 /joint_msg, 最多滞后 0.5s, 用它做基准会把
        # 已经生效的修正重复叠加, 是过冲的主要原因
        if self._track_base is None:
            self._track_base = [math.degrees(a) for a in self.current_angles[:5]]

        dx = cx - 313.9   # 光心 CX
        dy = cy - 232.6   # 光心 CY

        # 死区内 → 无需调整 (转弯/行进时用更小死区, 更早响应)
        if abs(dx) <= TRACK_THRESHOLD and abs(dy) <= TRACK_THRESHOLD:
            return

        # 微调 (0轴控制水平, 2轴控制俯仰): 阻尼 + 单帧上限
        step0 = 0.0
        step2 = 0.0
        if abs(dx) > TRACK_THRESHOLD:
            step0 = -math.copysign(
                min(abs(dx) * TRACK_GAIN * TRACK_DAMP, TRACK_STEP_MAX), dx)
        if abs(dy) > TRACK_THRESHOLD:
            step2 = math.copysign(
                min(abs(dy) * TRACK_GAIN * TRACK_DAMP, TRACK_STEP_MAX), dy)

        ang = list(self._track_base)
        ang[0] = max(-120.0, min(120.0, ang[0] + step0))
        ang[2] = max(-135.0, min(135.0, ang[2] + step2))
        self._track_base = ang   # 记录实际下发角, 下一帧在此基础上继续

        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in ang] + [self.current_angles[5]]
        cmd.motion_time_ms = int(CENTER_INTERVAL * 1000)
        self.cmd_pub.publish(cmd)

        self._motor_deadline = time.time() + CENTER_INTERVAL + DETECT_LATENCY_MARGIN
        self.get_logger().info(
            f'跟踪: dx={dx:.0f} dy={dy:.0f}px → 0轴{step0:+.1f}° 2轴{step2:+.1f}°'
        )

    # ── 光栅扫描: 4 条线找球 ──

    def _do_sweeping(self):
        """光栅扫描: 走一步 → 停稳 → 等一帧新检测 → 判定有无目标 → 下一步"""
        now = time.time()

        # 步进后先停稳, 只采信"停稳之后到达"的检测 (含无球哨兵), 避免运动模糊/旧帧误判
        if now >= self._sweep_ignore_until and self._sweep_last_step > 0.0:
            since = now - self._sweep_last_step
            if since < SWEEP_SETTLE:
                return
            fresh = self._pixel_msg_time >= self._sweep_last_step + SWEEP_SETTLE * 0.8
            if fresh and self._ball_data is not None:
                self.get_logger().info(
                    f'扫描中确认目标! 0轴={self._sweep_angle:.0f}°, '
                    f'关节2={self._sweep_joint2:.0f}°')
                self._ik_failed = False
                self._state = 'CENTERING'
                self._center_attempts = 0
                self._center_ang0 = math.degrees(self.current_angles[0])
                self._center_ang2 = math.degrees(self.current_angles[2])
                return
            if not fresh and since < SWEEP_SETTLE + SWEEP_DETECT_WAIT:
                return  # 还没等到停稳后的那一帧, 继续等

        # 当前扫描线扫完 → 进入下一条线; 全部扫完则失败
        line_done = (self._sweep_dir == 1 and self._sweep_angle >= self._sweep_target) or \
                    (self._sweep_dir == -1 and self._sweep_angle <= self._sweep_target)
        if line_done:
            self._sweep_line += 1
            if self._sweep_line >= len(RASTER_LINES):
                self._sweep_failed()
            else:
                self._start_sweep_line()
            return

        # 走一步后停车, 下一步由上面的"停稳+新帧确认"流程决定
        self._sweep_angle += SWEEP_STEP_DEG * self._sweep_dir
        if self._sweep_angle > SWEEP_MAX:
            self._sweep_angle = SWEEP_MAX
        elif self._sweep_angle < SWEEP_MIN:
            self._sweep_angle = SWEEP_MIN

        self._sweep_last_step = now

        # 发送关节指令: 0轴扫描角 + 关节2为该线角度, 其余关节固定
        ang = list(self._sweep_base_angles)
        ang[0] = self._sweep_angle
        ang[2] = self._sweep_joint2
        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in ang] + [self.current_angles[5]]
        cmd.motion_time_ms = SWEEP_MOVE_MS
        self.cmd_pub.publish(cmd)

        self.get_logger().info(
            f'扫描: 0轴={self._sweep_angle:.0f}°, 关节2={self._sweep_joint2:.0f}°')

    def _resume_sweeping_after_invalid(self, reason: str):
        """无效目标(超出工作范围等无法调整) → 忽略该目标, 0轴从当前位置继续扫描, 关节2不变"""
        self.get_logger().warn(
            f'{reason}, 忽略该目标: 关节2保持 {self._sweep_joint2:.0f}°, 0轴继续扫描')
        self._state = 'SWEEPING'
        self._idle_no_ball_time = 0.0
        # 显式恢复扫描基准姿态, 避免依赖旧值 (IDLE 直接检测到球时可能还是全0)
        self._sweep_base_angles = [0.0, 0.0, -3.0, -91.0, 0.0]
        # 0轴从当前位置继续按原方向扫, 不回起点 (避免当前扫描线内再次扫到同一无效目标)
        self._sweep_angle = math.degrees(self.current_angles[0])
        self._sweep_last_step = time.time()  # 重新开始: 等这一步停稳后再判定
        # 短暂忽略球检测, 让机械臂转过当前目标 (居中后球位于画面中心)
        self._sweep_ignore_until = time.time() + INVALID_RESUME_IGNORE
        # 立即发送继续扫描指令 (0轴当前角 + 关节2不变)
        ang = list(self._sweep_base_angles)
        ang[0] = self._sweep_angle
        ang[2] = self._sweep_joint2
        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in ang] + [self.current_angles[5]]
        cmd.motion_time_ms = MOTION_CENTER
        self.cmd_pub.publish(cmd)

    def _sweep_failed(self):
        """光栅扫描 4 条线均无结果 → 机械臂归位 + 底盘倒退 20cm → 倒退完成后蜂鸣 3 次结束"""
        self.get_logger().warn('=== 光栅扫描 4 条线均未找到球, 系统工作结束 ===')
        # 1. 机械臂归位到恢复角度
        cmd = ArmJointAngles()
        cmd.angles = [math.radians(a) for a in RESET_ANGLES] + [self.current_angles[5]]
        cmd.motion_time_ms = MOTION_RESET
        self.cmd_pub.publish(cmd)
        self.get_logger().info(
            f'机械臂归位: [{", ".join(f"{a:+.0f}" for a in RESET_ANGLES)}]°')
        # 2. 请求底盘倒退 20cm (与归位同时进行)
        msg = Float32()
        msg.data = float(FINISH_BACK_OFF)
        self.back_off_dist_pub.publish(msg)
        self.get_logger().info(f'请求底盘倒退 {FINISH_BACK_OFF * 100:.0f}cm')
        # 3. 进入结束等待状态
        self._state = 'FINISHING'
        self._finish_start_time = time.time()
        self._finish_busy_seen = False

    def _do_finishing(self):
        """等待底盘倒退完成 → 蜂鸣 3 次 → 终态"""
        if self._chassis_busy:
            self._finish_busy_seen = True
            return
        # 底盘已停止: 观察到过倒退(完成) 或 超时 → 蜂鸣结束
        if self._finish_busy_seen or (time.time() - self._finish_start_time > FINISH_TIMEOUT):
            self._beep_finish()
            self._state = 'FINISHED'

    def _beep_finish(self):
        """蜂鸣器响 3 次"""
        if not self._beep_ok:
            self.get_logger().warn('蜂鸣器不可用, 跳过鸣响')
            return
        try:
            for _ in range(BEEP_TIMES):
                GPIO.output(BEEP_PIN, 1)
                time.sleep(BEEP_ON_S)
                GPIO.output(BEEP_PIN, 0)
                time.sleep(BEEP_OFF_S)
            self.get_logger().info('蜂鸣器鸣响 3 次完成')
        except Exception as e:
            self.get_logger().warn(f'蜂鸣器鸣响失败: {e}')

    def _do_solving(self):
        """求解阶段: 确认拿到停稳后的新帧 → 请求 /get_goal → IK"""
        if self._ik_busy:
            return  # IK 正在计算中, 防止重复提交

        now = time.time()
        if self._solve_wait_start <= 0.0:
            self._solve_wait_start = now

        # 抓取距离必须来自"停稳之后"的检测帧: 运动中的模糊/抖动会让直径偏大或偏小
        data = self._ball_data
        frame_ok = (data is not None
                    and data[2] >= self._grasp_settle_time
                    and now - data[2] <= GRASP_FRAME_MAX_AGE)
        if not frame_ok:
            if now - self._solve_wait_start > GRASP_FRAME_TIMEOUT:
                self._fail('抓取前未等到停稳后的有效检测帧')
            return  # 等新帧, 不提交求解

        self._ik_busy = True

        # 调用 /get_goal 服务获取完整3D目标 (复用客户端)
        client = self.goal_client
        if not client.wait_for_service(timeout_sec=3.0):
            self._ik_busy = False
            self._fail('/get_goal 服务不可用')
            return

        req = GetGoal.Request()
        future = client.call_async(req)
        future.add_done_callback(self._goal_response_callback)

    def _goal_response_callback(self, future):
        """收到 /get_goal 响应后提交 IK 到线程池并行计算"""
        try:
            resp = future.result()
        except Exception as e:
            self._ik_busy = False
            self._fail(f'/get_goal 调用异常: {e}')
            return

        if not resp.success:
            self._ik_busy = False
            self._fail('/get_goal: 无有效目标')
            return

        self._last_target = np.array([resp.goal.x, resp.goal.y, resp.goal.z])
        target = self._last_target.copy()

        # 检查工作范围 (半球形: 水平径向 + z 随 r 收缩)
        # 注意: 单目测距在远距离会让 y/z 同步偏大 (实测 z≈0.5*y), 若先判 z 过高再"忽略目标",
        # 远球就会一直只扫描不动车。必须先判水平距离太远 → 请求底盘靠近, 靠近后 z 会自然回落。
        z = target[2]
        r = math.sqrt(target[0] ** 2 + target[1] ** 2)
        # 1) 水平距离太远 (超出臂展) → 底盘前进可解决 → 调整底盘
        if r > WORKSPACE['r_max']:
            self._ik_busy = False
            self._fail(
                f'目标水平距离太远: [{target[0]*100:.0f}, {target[1]*100:.0f}, {z*100:.0f}] cm '
                f'(r={r*100:.0f}cm)'
            )
            return
        # 2) z 过高 (球太高) → 底盘无法调整高度 → 忽略目标继续扫描
        if z > WORKSPACE['z_max']:
            self._ik_busy = False
            self._resume_sweeping_after_invalid(
                f'目标 z 过高: [{target[0]*100:.0f}, {target[1]*100:.0f}, {z*100:.0f}] cm '
                f'(上限 {WORKSPACE["z_max"]*100:.0f}cm)'
            )
            return
        # 3) z 过低 (球太低) → 强制夹到最低可达高度 z_min, 不忽略目标, 继续 IK
        if z < WORKSPACE['z_min']:
            self.get_logger().warn(
                f'目标 z 过低 ({z*100:.1f}cm), 强制夹到最低可达高度 {WORKSPACE["z_min"]*100:.0f}cm')
            z = WORKSPACE['z_min']
            target[2] = z
        # 4) 半球几何约束 (z 随 r 收缩) 仍不满足 → 底盘靠近可放宽 z_hi → 调整底盘
        if not self._in_workspace(target[0], target[1], target[2]):
            self._ik_busy = False
            self._fail(
                f'目标超出可达半球: [{target[0]*100:.0f}, {target[1]*100:.0f}, {z*100:.0f}] cm '
                f'(r={r*100:.0f}cm)'
            )
            return

        # 抓取目标 y 补偿: 向前伸 0.5cm (只影响 IK 目标, 不影响工作范围判断与视觉)
        target[1] += 0.005

        # 抓取目标 z 补偿: 统一向下 1cm (只影响 IK 目标, 不影响工作范围判断与视觉)
        target[2] -= 0.01

        q_start = [float(a) for a in self.current_angles[:5]]
        self.get_logger().info(
            f'目标: ({target[0]*100:.1f}, {target[1]*100:.1f}, {target[2]*100:.1f}) cm  |  '
            f'当前: [{", ".join(f"{math.degrees(a):+.1f}" for a in q_start)}] °'
        )
        self.get_logger().info('提交 IK 到线程池并行计算...')

        # 提交到线程池, 并行跑两条策略
        ik_future = self._ik_executor.submit(self._run_ik_parallel, target, q_start)
        ik_future.add_done_callback(self._ik_done_callback)

    def _run_ik_parallel(self, target, q_start):
        """IK 求解 (解析法: 固定 q4/q5, Jacobian 3×3)"""
        path, err = solve_ik_analytic(target, q_start)
        if err > 0.01:
            return None, err
        return path, err

    def _manual_target_cb(self, msg: Float32MultiArray):
        """手动目标订阅: 收到 [x, y, z] (厘米, base_link 坐标) 后直接移动到该位置, 不抓取"""
        if len(msg.data) < 3:
            self.get_logger().warn('手动目标数据不足, 需要 [x_cm, y_cm, z_cm]')
            return

        x = float(msg.data[0]) / 100.0
        y = float(msg.data[1]) / 100.0
        z = float(msg.data[2]) / 100.0
        target = np.array([x, y, z])

        if not self._in_workspace(x, y, z):
            r = math.sqrt(x * x + y * y)
            self.get_logger().warn(
                f'手动目标超出工作范围: [{x*100:.0f}, {y*100:.0f}, {z*100:.0f}] cm (r={r*100:.0f}cm)')
            return

        if self._ik_busy:
            self.get_logger().warn('IK 计算中, 忽略本次手动目标')
            return

        self._ik_busy = True
        self._manual_move = True
        self._last_target = target
        q_start = [float(a) for a in self.current_angles[:5]]
        self.get_logger().info(
            f'手动目标 ({x*100:.1f}, {y*100:.1f}, {z*100:.1f}) cm → 提交 IK 求解...')
        ik_future = self._ik_executor.submit(self._run_ik_parallel, target, q_start)
        ik_future.add_done_callback(self._ik_done_callback)

    def _ik_done_callback(self, future):
        """IK 计算完成回调 (在线程池线程中执行)"""
        self._ik_busy = False
        manual = self._manual_move
        self._manual_move = False

        try:
            path, err = future.result()
        except Exception as e:
            self._ik_busy = False
            if manual:
                self.get_logger().warn(f'手动目标 IK 线程异常: {e}')
                self._state = 'IDLE'
                return
            self._fail(f'IK 线程异常: {e}')
            return

        if path is None or len(path) < 2:
            self._ik_busy = False
            if manual:
                self.get_logger().warn('手动目标 IK 求解失败')
                self._state = 'IDLE'
                return
            self._fail('IK 求解失败')
            return

        final_q = path[-1]
        final_deg = [math.degrees(q) for q in final_q]

        for i in range(5):
            limit = ANGLE_LIMITS_DEG[i]
            if final_deg[i] < -limit or final_deg[i] > limit:
                self._ik_busy = False
                if manual:
                    self.get_logger().warn(f'手动目标 轴{i+1} 超限位: {final_deg[i]:.0f}°')
                    self._state = 'IDLE'
                    return
                self._fail(f'轴{i+1} 超限位: {final_deg[i]:.0f}°')
                return

        self.get_logger().info(
            f'IK 成功 [{", ".join(f"{d:+.1f}" for d in final_deg)}] °  |  误差={err*1000:.1f}mm'
        )

        cmd = ArmJointAngles()
        cmd.angles = [float(q) for q in final_q] + [self.current_angles[5]]
        cmd.motion_time_ms = MOTION_SOLVE
        self.cmd_pub.publish(cmd)

        if manual:
            self.get_logger().info(f'手动移动到目标位, 等待 {MOTION_SOLVE}ms 到位')
            self._state = 'MANUAL_MOVE'
        else:
            self.get_logger().info(f'已发送 {len(cmd.angles)} 轴指令 → 等待 {MOTION_SOLVE}ms 到位')
            self._state = 'GRASPING'
        self._state_start_time = time.time()

    def _do_manual_move(self):
        """手动移动到位后回到 IDLE (不抓取、不归位)"""
        if time.time() - self._state_start_time < MOTION_SOLVE / 1000.0:
            return
        self.get_logger().info('✅ 手动移动到位')
        self._state = 'IDLE'
        self._last_catch = time.time()  # 触发冷却, 避免立即被自动抓取流程打断

    # ── 放置-开爪-归位 循环 ──

    def _do_grasping(self):
        """等待固件 MOTION_SOLVE 时间完成后发送 catch 命令"""
        if time.time() - self._state_start_time < MOTION_SOLVE / 1000.0:
            return

        self.get_logger().info('✅ GRASPING 完成 → 发送 catch 命令')
        msg = String()
        msg.data = 'catch'
        self.gripper_pub.publish(msg)
        self._state = 'GRASPING_WAIT'
        self._state_start_time = time.time()

    def _do_grasping_wait(self):
        """等待夹爪夹紧"""
        if time.time() - self._state_start_time < GRIPPER_CATCH_WAIT:
            return
        self.get_logger().info('✅ GRASPING_WAIT 完成 → 轴5 左右转 90°')
        self._state = 'SHAKING'
        self._shake_step = 0
        self._cmd_sent = False

    def _do_shaking(self):
        """抓取合爪后腕部(joint5, index4)左右转 90°: 从当前位→-90°→+90°→0°(绝对), 完成后进入放置"""
        if not self._cmd_sent:
            ang_deg = SHAKE_ANGLES[self._shake_step]
            cmd = ArmJointAngles()
            # 前4轴(index0-3)与夹爪(index5)保持不变, 只转 index4
            cmd.angles = [float(a) for a in self.current_angles[:4]] + \
                         [math.radians(ang_deg), float(self.current_angles[5])]
            cmd.motion_time_ms = MOTION_SHAKE
            self.cmd_pub.publish(cmd)
            self._cmd_sent = True
            self._state_start_time = time.time()
            self.get_logger().info(
                f'轴5(index4) 转到 {ang_deg:+.0f}° | 等待 {MOTION_SHAKE}ms')
            return

        if time.time() - self._state_start_time < MOTION_SHAKE / 1000.0:
            return

        # 当前步完成, 进入下一步
        self._shake_step += 1
        if self._shake_step >= len(SHAKE_ANGLES):
            self.get_logger().info('✅ 轴5 左右转 90° 完成 → 移动到放置位置')
            self._state = 'PLACING'
            self._state_start_time = time.time()
            self._cmd_sent = False
        else:
            self._cmd_sent = False

    def _do_placing(self):
        """发送放置指令，等待固件 MOTION_PLACE 时间完成后打开夹爪"""
        if not self._cmd_sent:
            cmd = ArmJointAngles()
            cmd.angles = [math.radians(a) for a in PLACE_ANGLES] + [self.current_angles[5]]
            cmd.motion_time_ms = MOTION_PLACE
            self.cmd_pub.publish(cmd)
            self._cmd_sent = True
            self.get_logger().info(
                f'放置位姿: [{", ".join(f"{a:+.0f}" for a in PLACE_ANGLES)}] ° | 等待 {MOTION_PLACE}ms'
            )
            return

        if time.time() - self._state_start_time < MOTION_PLACE / 1000.0:
            return

        self.get_logger().info('✅ PLACING 完成 → 打开夹爪')
        self._state = 'OPENING'
        self._state_start_time = time.time()

    def _do_opening(self):
        """释放夹爪, 放置小球"""
        elapsed = time.time() - self._state_start_time

        if elapsed < 0.5:
            self.get_logger().info('释放小球 → 发送 release 命令')
            msg = String()
            msg.data = 'release'
            self.gripper_pub.publish(msg)
            return

        if elapsed < GRIPPER_OPEN_WAIT:
            return

        self.get_logger().info('✅ OPENING 完成 → 归位')
        self._state = 'RESETTING'
        self._state_start_time = time.time()
        self._cmd_sent = False

    def _do_resetting(self):
        """发送归位指令，等待固件 MOTION_RESET 时间完成后回到 IDLE"""
        if not self._cmd_sent:
            cmd = ArmJointAngles()
            cmd.angles = [math.radians(a) for a in RESET_ANGLES] + [self.current_angles[5]]
            cmd.motion_time_ms = MOTION_RESET
            self.cmd_pub.publish(cmd)
            self._cmd_sent = True
            self._state_start_time = time.time()  # 从发命令时刻开始计时归位
            self.get_logger().info(
                f'归位: [{", ".join(f"{a:+.0f}" for a in RESET_ANGLES)}] ° | 夹爪保持打开 | 等待 {MOTION_RESET}ms'
            )
            return

        if time.time() - self._state_start_time < MOTION_RESET / 1000.0:
            return

        self.get_logger().info('✅ RESETTING 完成 → 准备下一次抓取')
        self._last_catch = time.time()
        self._state = 'IDLE'


def main():
    rclpy.init()
    node = ArmCatchNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()