# UI -> 车辆接口的模式与手动控制指令。
std_msgs/Header header
string mode                  # OFF / MANUAL / AUTO / ESTOP；空表示不改变模式
bool tx_enable               # 控制发送总使能
bool tx_enable_valid         # 为 True 时 tx_enable 生效
float32 target_angle_deg     # 手动目标转角（方向盘角，度），MANUAL 模式生效
float32 angle_spd_deg_s      # 手动角速度上限（°/s），0 表示沿用当前值
int32 torque_pct             # 手动力矩上限（0~100），-1 表示沿用当前值
bool heartbeat               # True 表示一次心跳，UI 以 >=5 Hz 发送
