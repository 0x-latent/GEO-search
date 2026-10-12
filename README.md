
## 认证与授权标准

本应用接入/变更认证入口时遵循 [统一标准 v1](../service-portal/docs/security/AUTHORIZATION_STANDARD_V1.md)，
同时参照 [本轮盘点](../service-portal/docs/security/AUTHORIZATION_AUDIT_2026-10-10.md) 和
[上线清单](../service-portal/docs/security/ROLLOUT_CHECKLIST.md)。免登录不免业务对象授权。


## 门户稳定身份与历史归属

网关需覆盖 `X-Portal-Subject`，GEO 使用不可变 subject 构造个人配置、任务、调查和结果的归属键；缺少 subject 或可信网关密钥时拒绝。没有独立本地账号创建入口。显示用户名仍来自门户，改名不改变个人数据归属。

历史用户名归属不会被同名门户用户自动认领。迁移前审阅归属，使用 `GEO_PORTAL_OWNER_BINDINGS` JSON 配置 `{ "门户 subject": "历史数据用户名" }`；映射值必须唯一，不得给两个 subject 分配同一历史归属，且映射建立后应保持不变。未登记的历史个人数据保留在原位置，普通用户不可自动访问，全局管理员仍可审阅。上线前备份并核对映射，禁止用同名猜测补全。邀请投稿继续使用独立邀请凭据；共享业务资料受众维持原业务规则。


项目审批人从受保护的门户人员目录选择，新审批节点保存稳定 subject，用户名仅作展示；前后端均按 subject 判断审批席位。已有不含 subject 的节点继续使用经审阅的历史 owner 映射，不能用当前同名用户自动认领。无需改动已有表结构或批量重写历史项目。

配置 `GEO_PORTAL_URL` 为门户服务根地址（含 `/portal`），`GEO_PORTAL_IDENTITY_CLIENT_ID=geo`、`GEO_PORTAL_IDENTITY_CLIENT_KEY` 为独立的至少 32 字符服务凭据。在门户 `PORTAL_IDENTITY_CLIENTS` 中登记同名客户端，限制为 `apps: ["geo"]`；不得复用网关密钥。目录缺失、故障或人员已撤权时拒绝新建审批流程，已有项目和审批不依赖目录查询。跨主机调用使用 TLS 或受控私网。发布时同步更新前端和后端；新建项目 API 的审批节点使用 `subject`，不再接受手填用户名作为席位依据。
