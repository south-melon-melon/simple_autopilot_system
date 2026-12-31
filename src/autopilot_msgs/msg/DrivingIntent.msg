# 驾驶员意图请求，由 UI 或测试工具发布，plan_node 消费。
# 请求号 intent_id 由发布端递增分配，同一请求的取消沿用原号。
std_msgs/Header header
uint64 intent_id         # 请求编号，0 表示无效
string kind              # 空表示无请求；LANE_CHANGE / JUNCTION
int32 dir                # LANE_CHANGE：-1 右、+1 左；JUNCTION：-1 右、0 直行、+1 左
bool cancel              # true 表示取消当前请求
float32 valid_s          # 请求有效期，s；超过后视为过期，0 表示不自动过期
uint32 segment_id
string source_id
