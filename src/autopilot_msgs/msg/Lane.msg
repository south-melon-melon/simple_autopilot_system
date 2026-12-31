# 自车坐标系 ego 地面折线（FLU）：x 向前、y 向左，z 取地面高度；坐标为曝光时刻 ego 坐标系。
float32 score
float32[] x            # 前向，m
float32[] y            # 左向，m，左为正
uint32 lane_id         # 持久边界 ID，0 表示本帧新出现且尚未分配
uint8 side             # 0 未知，1 左侧边界，2 右侧边界
float32 vis_y_max      # 可见最远纵向距离（沿 x 前），m
float32 quality        # 0 到 1，观测质量
bool extrapolated      # 是否包含超出有效观测的外推段
