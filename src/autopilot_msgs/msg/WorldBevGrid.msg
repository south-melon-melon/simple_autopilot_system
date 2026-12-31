# 环境模型融合后的环境栅格，规划系滚动栅格（规划系与 ego 同轴同向：x 前、y 左，原点为快照时刻自车后轴中心地面投影）。
# 数组按行展开：索引 i = ix * ny + iy，ix = 0..nx-1 对应 x = x_min + (ix + 0.5) * resolution（向前，0..70），
# iy = 0..ny-1 对应 y = y_min + (iy + 0.5) * resolution（向左，-32..32）。
# header.stamp 为环境快照参考时刻。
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
float32 x_min
float32 y_min
float32 resolution
uint32 nx
uint32 ny
uint8[] free                  # 0 或 255，有未过期空闲证据
uint8[] occupancy             # 0 或 255，当前目标、静态记忆占据
uint8[] occupancy_static      # 0 或 255，静态占据，用于否定空闲证据
uint8[] drivable              # 可行驶概率 × 255，0 表示未观测或无效
uint8[] visible               # 0 或 255，有可行驶观测覆盖
float32 obs_age_s             # s，快照时刻减目标最近观测时刻
