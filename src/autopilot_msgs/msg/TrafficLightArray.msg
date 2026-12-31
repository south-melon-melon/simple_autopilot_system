std_msgs/Header header
uint32 frame_index     # 感知帧序号，与障碍、栅格、车道线共用
string source_id
uint64 session_id
uint32 segment_id
bool result_valid
string status
string reason
builtin_interfaces/Time input_stamp
builtin_interfaces/Time output_stamp
float32 compute_ms
autopilot_msgs/TrafficLight[] lights
