# 自车坐标系 ego FLU 的 BEV 栅格（x 向前、y 向左）。数组按行优先展开，索引 i = ix * ny + iy：
#   ix = 0..nx-1 沿 x 向前，格中心 x = x_min + (ix + 0.5) * resolution（默认 x∈[0,70]，nx=280）
#   iy = 0..ny-1 沿 y 向左，格中心 y = y_min + (iy + 0.5) * resolution（默认 y∈[-32,32]，ny=256）
std_msgs/Header header
uint32 frame_index
string source_id
uint64 session_id
uint32 segment_id
bool result_valid
string status
string reason
builtin_interfaces/Time input_stamp
builtin_interfaces/Time output_stamp
float32 compute_ms
float32 x_min
float32 y_min
float32 resolution
uint32 nx
uint32 ny
int16[] drivable       # 可行驶概率 × 255，无效格为 -1
uint8[] obstacle       # 0 或 255
uint16[] height_cm     # 障碍顶高度，0 到 600
uint8[] valid          # 0 或 255
