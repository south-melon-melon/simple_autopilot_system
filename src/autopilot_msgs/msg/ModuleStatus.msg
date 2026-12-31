# 模块状态。各模块统一用该消息发布健康状态、输入年龄与当前会话信息。
# header.stamp 为状态生成时刻；原始观测时间放在 input_stamp / input_stamps。
std_msgs/Header header
string module                 # 模块名，例如 world_model / prediction / safety
string source_id              # 数据来源：phone / sample / offline / vehicle
uint64 session_id             # 模块本次运行会话，进程重启后变化
uint32 segment_id             # 连续数据段编号，片段切换或时间倒退时变化
uint32 frame_index            # 对应帧号；无帧概念时为 0
bool result_valid                    # 当前结果是否可用于下游决策
string status                 # INITIALIZING / WAITING_INPUT / RUNNING / DEGRADED / ERROR / NOT_IMPLEMENTED
string reason                 # 无效、降级或未实现原因
builtin_interfaces/Time input_stamp   # 实际消费的最新输入时间
builtin_interfaces/Time output_stamp  # 状态生成时间
float32 compute_ms            # 最近一次计算耗时
string[] input_names          # 各输入分支名称，例如 objects / lanes / bev
builtin_interfaces/Time[] input_stamps  # 与 input_names 对应的原始输入时间
float32[] input_ages          # 与 input_names 对应的输入年龄，s；缺失为 -1
string detail                 # 附加诊断文本，可为空
