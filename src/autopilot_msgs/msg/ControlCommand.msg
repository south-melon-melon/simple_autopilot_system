# 控制指令。输入 PlanState 轨迹为 ego/规划系 FLU（x 前、y 左），执行器/转向约定见 control 节点。
std_msgs/Header header
float32 steer          # 归一化转向指令，-1 到 1
float32 throttle       # 0 到 1
float32 brake          # 0 到 1
float32 delta_deg      # 最终受限后与 steer 一致的前轮转角需求
float32 a_cmd          # 加速度指令
float32 v_err          # 参考速度减实际速度
uint32 plan_frame      # 所引用的规划观测帧号
bool vetoed            # 独立安全否决是否生效
string veto_reason     # 否决原因
float32 steer_raw      # 限幅前的归一化转向需求
float32 delta_raw_deg  # 限幅前的前轮转角需求
float32 plan_age       # s，控制时刻减规划消息时间
float32 obs_age        # s，控制时刻减规划所用观测曝光时刻
uint64 session_id      # 控制模块本次运行会话
uint32 segment_id
uint64 plan_session_id # 所引用的规划会话
string source_id
