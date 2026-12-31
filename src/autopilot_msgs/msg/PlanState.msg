# 规划输出。ycoef 为车道中心线在规划坐标系下的二次拟合 y = c2 x^2 + c1 x + c0；
# 规划坐标系与自车坐标系 ego（FLU）同轴同向：x 向前、y 向左，原点为规划时刻自车后轴中心地面投影。
# traj_* 为带时间的轨迹点，参考坐标系为 header.stamp 时刻的规划系（即该时刻 ego），时间相对 header.stamp。mode：0 正常，1 受限，2 失效；permission：ALLOW/REFUSE/LIMITED/FAILED。
std_msgs/Header header
string state
float32 v_ref
float32 v_set
float32 v_curve
bool curve_active
bool curve_fast
float32 kappa_max
float32[3] ycoef
bool perc
float32 gap
float32 gap_des
float32 s_rem
bool has_a_ff
float32 a_ff
float32 a_min
bool emg
bool hold
string lc_phase
float32 lc_w
string target_kind
uint8 mode            # 0 正常，1 受限，2 失效
string mode_reasons
string behavior       # LANE_KEEP / OFFSET / BYPASS / STOP / LANE_CHANGE / JUNCTION
string permission     # ALLOW / REFUSE / LIMITED / FAILED
string reject_reasons # 被拒绝候选及原因
uint32 obs_frame      # 本次决策所用目标观测帧号
float32 obs_age       # s，当前时刻减目标观测曝光时刻
bool stale
float32 lat_target    # m，目标横向偏移，左为正
float32[] traj_t      # s，相对 header.stamp
float32[] traj_x      # 规划系 x 向前（与 ego 同轴），m
float32[] traj_y      # 规划系 y 向左，m，左为正
float32[] traj_heading
float32[] traj_kappa
float32[] traj_v
float32[] traj_a
float32 traj_t_end      # s，轨迹最后一点的相对时间，控制层用于过期检查
string v_ref_reason     # 限速/目标速度约束来源
uint64 session_id       # 规划模块本次运行会话
uint32 segment_id
string source_id        # 数据来源
bool valid              # 授权轨迹是否可用于下游执行；失效规划为 false
string status           # RUNNING / DEGRADED / ERROR
builtin_interfaces/Time input_stamp   # 所消费的最新观测时间
builtin_interfaces/Time output_stamp  # 本结果生成时间
float32 compute_ms      # 本次规划计算耗时
uint64 intent_id        # 当前生效或最近处理的意图请求号，0 表示无
string intent_state     # NONE / PENDING / ACTIVE / COMPLETED / REJECTED
string intent_reason    # 意图拒绝、取消或完成的原因
