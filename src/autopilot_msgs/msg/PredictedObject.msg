# 单个目标未来轨迹。数组按时间点对齐，t 相对消息 header.stamp，单位 s；x/y 为世界系，m。
uint32 track_id
string class_name
uint8 class_id
float32[] t
float32[] x
float32[] y
float32[] yaw
float32[] v
float32 confidence
