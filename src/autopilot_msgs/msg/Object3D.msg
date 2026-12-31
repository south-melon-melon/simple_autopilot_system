# 自车坐标系 ego 3D 障碍物（FLU）：x 向前、y 向左、z 向上，单位 m；原点为后轴中心地面投影。
# 坐标为曝光时刻（header.stamp）的 ego 坐标系。
uint32 track_id        # 跟踪 ID，0 表示未跟踪
uint8 class_id         # 0 Car, 1 Truck, 2 Bus, 3 Pedestrian, 4 Bicycle, 5 Motorcycle
string class_name
float32 confidence
float32 x              # ego 前向，m
float32 y              # ego 左向，m
float32 z              # 高度，m
float32 length         # 沿朝向
float32 width
float32 height
float32 yaw            # 绕 +z 逆时针，0 指向 +x(前)，pi/2 指向 +y(左)
float32 vx             # ego 前向速度，前为正，m/s
float32 vy             # ego 左向速度，左为正，m/s
bool tracked
float32 obs_age        # s，当前时刻减该目标最近量测的曝光时刻
uint8 confirm_state    # 0 暂定风险候选，1 确认轨迹
uint8 motion_state     # 0 运动未知，1 静止，2 运动
bool risk              # 是否可能侵入当前自车纵向通道或车身扫掠区
float32 sigma_x        # 世界系位置标准差，m
float32 sigma_y
float32 sigma_vx       # 世界系速度标准差，m/s
float32 sigma_vy
uint8 occluded_frames  # 连续未见帧数
