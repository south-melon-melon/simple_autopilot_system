# 环境模型融合后的世界系目标。世界系：X 向东、Y 向北，单位 m。
# 字段对应 EnvModel.predict 的输出，规划侧据此重建目标字典，不再直接使用感知原始目标。
uint32 track_id               # 融合后的目标 ID，不能跨 session_id 直接复用
string class_name
uint8 class_id
float64 wx                    # 世界系 X
float64 wy                    # 世界系 Y
float64 vwx                   # 世界系 X 方向速度
float64 vwy                   # 世界系 Y 方向速度
float64 length                # 沿朝向
float64 width
float64 height
float64 sigma_x               # 世界系位置标准差，m
float64 sigma_y
bool risk                     # 是否可能侵入当前自车纵向通道或车身扫掠区
uint8 confirm_state           # 0 暂定风险候选，1 确认轨迹
uint8 motion_state            # 0 运动未知，1 静止，2 运动
float64 age_s                 # s，快照时刻减最近量测曝光时刻
float64 confidence
uint32 occluded               # 连续未见帧数加遮挡帧数
bool unknown_motion           # 运动状态未知
float64 yaw_w                 # 世界系朝向
bool yaw_known                # 朝向是否由速度方向确定
