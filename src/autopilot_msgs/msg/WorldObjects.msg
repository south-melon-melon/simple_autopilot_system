# 环境模型融合后的目标集合。header.stamp 为环境快照参考时刻；ref_x/ref_y/ref_heading 为该时刻自车位姿（世界系），目标位置为世界系。
std_msgs/Header header
uint32 frame_index            # 对应感知帧号
uint64 session_id             # world_model 本次运行会话
uint32 segment_id
string source_id
bool result_valid
string status
string reason
builtin_interfaces/Time input_stamp   # 实际消费的最新观测时间
builtin_interfaces/Time output_stamp  # 快照生成时间
float32 compute_ms
float64 ref_x                 # 快照参考位姿：世界系 X，m
float64 ref_y                 # 快照参考位姿：世界系 Y，m
float64 ref_heading           # 快照参考位姿：航向，rad，自 +X 逆时针
float64 pose_quality          # 快照时刻自车位姿质量
string pose_status            # 快照时刻自车位姿状态：interp / hold / extrap / invalid
string trigger                # 快照触发来源：obs / risk / timer
bool risk_pending             # 本次目标更新包含暂定风险候选（confirm_state=0）
autopilot_msgs/WorldObject[] objects
