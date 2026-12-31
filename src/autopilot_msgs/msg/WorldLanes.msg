# 环境模型融合后的车道边界与中心线快照。header.stamp 为环境快照参考时刻；
# 规划坐标系（与 ego FLU 同轴同向）：x 向前、y 向左，原点为该时刻自车后轴中心地面投影。
std_msgs/Header header
uint32 frame_index            # 对应感知帧号
uint64 session_id             # world_model 本次运行会话
uint32 segment_id
string source_id
bool result_valid
string status
string reason
builtin_interfaces/Time input_stamp
builtin_interfaces/Time output_stamp
float32 compute_ms
float64 ref_x                 # 快照参考位姿：世界系 X，m
float64 ref_y                 # 快照参考位姿：世界系 Y，m
float64 ref_heading           # 快照参考位姿：航向，rad，自 +X 逆时针
float64 pose_quality          # 快照时刻自车位姿质量
string pose_status            # 快照时刻自车位姿状态
string trigger                # 快照触发来源：obs / risk / timer
bool has_snapshot             # 车道中心线快照是否可用；false 时数组为空
float64[] xs                  # 规划系纵向采样，m
float64[] y                   # 规划系中心线横向，m，左为正
float64[] kappa               # 曲率，1/m
float64[] ycoef               # 二次拟合 y = c2 x^2 + c1 x + c0；不足 3 项为空
float64 vis                   # 有效可见最远纵向距离，m
float64 width                 # 车道宽度估计，m
bool single_side              # 是否单侧边界补齐
bool conflict                 # 车道候选是否冲突
bool degraded                 # 是否退化到历史中心线传播
uint32[] boundary_ids         # 选中的持久边界 ID
float64 x_hi                  # 中心线采样上界，m
float64 x_lo                  # 中心线采样下界，m
autopilot_msgs/Lane[] lanes   # 融合后的带持久 ID 边界（ego FLU：x 前、y 左），供显示与调试
