# 红绿灯灯框及其灯头。图像系坐标为感知评估图像（1280x720）像素；x、y 为按灯高平面反投影后的
# ego 自车坐标系（FLU：x 向前、y 向左、z 向上，单位 m，曝光时刻 ego）。
string box_class        # 灯框类别：traffic_light / pedestrian_light / countdown_light / other_traffic_light / tunnel_indicator_light
float32 box_score
float32[4] box          # 灯框 x0, y0, x1, y1
uint8 head_count        # 落在该灯框内的灯头数
string head_type        # 灯头类型；无灯头时为空
float32 head_score      # 无灯头时为 0
float32[4] head_box     # 灯头 x0, y0, x1, y1；无灯头时全为 0
uint8 color             # 0 未知，1 红，2 黄，3 绿
bool in_corridor        # 灯框中心是否落在自车车道走廊内
bool forward            # 是否作用于自车前进方向：in_corridor 且灯头类型属于前进类型
bool located            # x、y 是否有效
float32 x               # 按灯高平面反投影的 ego 前向位置，m
float32 y               # 按灯高平面反投影的 ego 左向位置，m，左为正
