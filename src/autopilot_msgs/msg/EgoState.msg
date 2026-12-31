# 自车状态。世界系：X 向东、Y 向北；heading 为从 +X 逆时针的航向角。
# 自车坐标系 ego 为 FLU：x 向前、y 向左、z 向上，原点为车辆后轴中心在地面上的投影。
std_msgs/Header header
float32 v_long         # 纵向速度，前为正
float32 v_lat          # ego 横向速度，左为正
float32 yaw_rate       # 绕 +z，左转为正
float32 heading
float32 x
float32 y
float32 steer_deg      # 实际前轮转角，无反馈时为 0
uint8 source           # 0 手机，1 车辆接口
bool valid
uint32 segment_id      # 片段代号，循环播放或切换片段时递增，下游据此清空状态
uint64 session_id      # 定位模块本次运行会话，进程重启后变化
string source_id       # 数据来源：phone / sample / offline / vehicle
uint32 frame_index     # 递增帧号
