
## 认证与授权标准

本应用接入/变更认证入口时遵循 [统一标准 v1](../service-portal/docs/security/AUTHORIZATION_STANDARD_V1.md)，
同时参照 [本轮盘点](../service-portal/docs/security/AUTHORIZATION_AUDIT_2026-10-10.md) 和
[上线清单](../service-portal/docs/security/ROLLOUT_CHECKLIST.md)。免登录不免业务对象授权。


## 门户稳定身份与历史归属

网关需覆盖 `X-Portal-Subject`，GEO 使用不可变 subject 构造个人配置、任务、调查和结果的归属键；缺少 subject 或可信网关密钥时拒绝。没有独立本地账号创建入口。显示用户名仍来自门户，改名不改变个人数据归属。

历史用户名归属不会被同名门户用户自动认领。迁移前审阅归属，使用 `GEO_PORTAL_OWNER_BINDINGS` JSON 配置 `{ "门户 subject": "历史数据用户名" }`；映射值必须唯一，不得给两个 subject 分配同一历史归属，且映射建立后应保持不变。未登记的历史个人数据保留在原位置，普通用户不可自动访问，全局管理员仍可审阅。上线前备份并核对映射，禁止用同名猜测补全。邀请投稿继续使用独立邀请凭据；共享业务资料受众维持原业务规则。
