# 车辆侧为当前意图请求提供的执行支撑证据，由车辆接口发布，plan_node 消费。
# 实车单前视没有对应输入时字段保持默认值，规划按拒绝路径处理。
std_msgs/Header header
uint64 intent_id         # 对应请求号；仅当与当前请求一致时采用
bool rear_obs_available  # 是否有侧后观测
bool has_front_gap       # 目标车道前方净距是否有效
float32 front_gap        # m，目标车道前车净距
bool has_rear_gap        # 目标车道后方净距是否有效
float32 rear_gap         # m，目标车道后车净距
bool junction_permit     # 路口通行许可
bool exit_available      # 路口出口可用
string exit_key          # 隐路口出口标识（left / straight / right）
float32[] exit_polyline_x  # 规划系出口折线 x（前）
float32[] exit_polyline_y  # 规划系出口折线 y（左）
uint32 segment_id
string source_id
