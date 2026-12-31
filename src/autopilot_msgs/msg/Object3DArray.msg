std_msgs/Header header
uint32 frame_index     # 感知帧序号，同一帧的障碍、栅格、车道线共用
string source_id       # 数据来源
uint64 session_id      # 感知模块本次运行会话
uint32 segment_id      # 连续数据段编号
bool result_valid             # 本帧是否可用于下游决策
string status          # RUNNING / DEGRADED / ERROR 等
string reason          # 无效或降级原因
builtin_interfaces/Time input_stamp   # 图像曝光时间
builtin_interfaces/Time output_stamp  # 结果生成时间
float32 compute_ms
autopilot_msgs/Object3D[] objects
