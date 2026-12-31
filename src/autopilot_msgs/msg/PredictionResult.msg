# 预测结果。第一版为占位：objects 为空、valid=false、status=NOT_IMPLEMENTED。
# 规划不得把空预测误当成“所有目标未来轨迹为空”，第一版规划不依赖预测结果。
std_msgs/Header header
uint32 frame_index
uint64 session_id             # prediction 模块本次运行会话
uint32 segment_id
string source_id
bool result_valid
string status
string reason
uint64 world_session_id       # 所引用的 world_model 会话
builtin_interfaces/Time input_stamp
builtin_interfaces/Time output_stamp
float32 compute_ms
autopilot_msgs/PredictedObject[] objects
