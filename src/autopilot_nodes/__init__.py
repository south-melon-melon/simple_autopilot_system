# -*- coding: utf-8 -*-
"""自动驾驶系统节点包，按模块分 12 个子包。

子包与进程对应关系：
  common            配置、消息元数据、指标落盘、坐标与几何公共函数
  localization      ego_node；位姿历史与位姿-观测时间对齐
  perception        perception_node；目标、车道线、可行驶区域、红绿灯
  world_model       world_model_node；感知后融合与快照
  prediction        prediction_node；第一版占位，NOT_IMPLEMENTED
  planning          plan_node；多候选局部轨迹与安全判断
  control           control_node；横纵向控制
  safety            SafetyMonitor，由 planning 进程内调用，尚无独立进程
  vehicle_interface vehicle_mock_node；mock 车辆接口
  sensor_bridge     手机桥接入口 camera_node、样例数据 sample_node
  visualization     panel_node、viz_node
  diagnostics       diagnostic_node；汇总各模块状态

运行方式：python -m autopilot_nodes.<子包>.<模块>；只有一个节点的子包也可
python -m autopilot_nodes.<子包>。所有节点必须在导入 rclpy、numpy 之前导入
autopilot_nodes.bootstrap，由它补齐 Windows DLL 搜索路径。
"""
