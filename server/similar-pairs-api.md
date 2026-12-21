# Mem0 批量相似记忆对接口文档（`POST /memories/similar-pairs`）

面向 ERP（`app-workflow`）冲突检测与重复记忆扫描的只读 HTTP 接口。直接复用 Mem0 PostgreSQL（pgvector）中已落库的向量与 HNSW 余弦索引（`memories_hnsw_idx`），避免逐条调 `/search` 重复计算 Embedding。

---

## 一、接口基本信息

- **URL**：`POST {mem0-base-url}/memories/similar-pairs`
- **Content-Type**：`application/json`
- **鉴权**：`X-API-Key: <API_KEY>`（或 `Authorization: Bearer <JWT>`）
  - 要求具备 `admin` 角色，或使用 `ADMIN_API_KEY`（与未限定 scope 的 `GET /memories` 权限一致）；普通用户 Key 返回 `403`。
- **只读与超时**：查询在只读事务中执行。`statement_timeout = 30s` 限制单条 SQL 的执行时间，不包括等待连接池分配连接的时间。
- **近似检索**：服务端先过滤候选，再限制近邻数量。pgvector 0.8.0 及以上版本支持 HNSW 迭代扫描。本接口仅在当前事务内启用 `strict_order`，过滤后候选不足时继续搜索，直到找到足够的候选或达到扫描上限。这不能保证找出所有符合阈值的配对。
- **隐私边界**：响应**仅返回 `submissionId` 对与相似度**，不返回记忆正文或 `payload`。

---

## 二、请求参数（JSON Body）

| 字段 | 类型 | 必填 | 默认值 | 约束与说明 |
|---|---|---|---|---|
| `merchantNo` | `string` | **是** | — | 商户号（如 `"AT"`）；去首尾空白后非空且不含空白字符 |
| `userId` | `string \| null` | 否 | `null` | 匹配 `payload.user_id`（ERP 共享空间建议传 `"ANTENET_GLOBAL"`）；传入时不可含空白字符 |
| `seedSubmissionIds` | `int64[] \| null` | 否 | `null` | **不传 / `null`**：走全库游标分页模式；<br>**`[]`（空数组）**：不查库直接返回空结果；<br>**非空数组**：走定向/增量模式，须为正整数，服务端自动去重，上限 **1000** 条 |
| `afterSubmissionId` | `int64` | 否 | `0` | 仅游标分页模式生效，`>= 0`；扫描 `submissionId > afterSubmissionId` 的种子 |
| `seedPageSize` | `int` | 否 | `500` | 仅游标分页模式生效，范围 `1 ~ 1000`；每页扫描的去重种子数 |
| `topK` | `int` | 否 | `8` | 范围 `1 ~ 20`；每个种子最多保留的相似近邻数 |
| `minScore` | `float` | 否 | `0.85` | 有限浮点数，范围 `0.5 ~ 1.0`；最低余弦相似度（`1 - cosine_distance`） |
| `layers` | `string[] \| null` | 否 | `null` | 可选，按 `payload.layer` 过滤种子与候选（如 `["L1", "L2", "L3"]`） |
| `showExpired` | `bool` | 否 | `false` | 是否包含已过期记忆（默认按 `payload.expiration_date` 排除已过期记录） |

---

## 三、响应结构（HTTP 200）

```json
{
  "results": [
    {
      "leftId": 10198,
      "rightId": 10241,
      "score": 0.9612,
      "isScoreOne": false
    },
    {
      "leftId": 9832,
      "rightId": 10245,
      "score": 1.0,
      "isScoreOne": true
    }
  ],
  "seedCount": 500,
  "nextAfterSubmissionId": 12580,
  "hasMore": true
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `results` | `array` | 无向去重后的相似对列表，按 `score DESC, leftId ASC, rightId ASC` 排序 |
| `results[].leftId` | `int64` | 较小的 `submissionId`（严格满足 `leftId < rightId`） |
| `results[].rightId` | `int64` | 较大的 `submissionId` |
| `results[].score` | `float` | 余弦相似度，范围 `[minScore, 1.0]` |
| `results[].isScoreOne` | `bool` | `score >= 0.999999` 时为 `true`（同向量/精确等价） |
| `seedCount` | `int` | 本批实际在库中匹配并扫描到的有效种子条数（按 `submissionId` 去重，自动跳过脏 ID 与空向量） |
| `nextAfterSubmissionId` | `int64` | 本批实际扫描到的最大 `submissionId`；无匹配种子时为 `0`；显式传 `seedSubmissionIds: []` 时回显入参 `afterSubmissionId` |
| `hasMore` | `bool` | 是否还有下一页种子。定向模式恒为 `false`；游标模式内部按 `seedPageSize + 1` 精确判断（总数恰好整除 `seedPageSize` 时末页直接为 `false`） |

---

## 四、调用示例

### 1. 全库游标分页扫描（不传 `seedSubmissionIds`）

首页传 `afterSubmissionId: 0`，后续页将上一页返回的 `nextAfterSubmissionId` 作为新的 `afterSubmissionId`，直到 `hasMore == false`：

```bash
curl -sS -X POST "${MEM0_BASE_URL}/memories/similar-pairs" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MEM0_API_KEY}" \
  -d '{
    "merchantNo": "AT",
    "userId": "ANTENET_GLOBAL",
    "afterSubmissionId": 0,
    "seedPageSize": 500,
    "topK": 8,
    "minScore": 0.85,
    "showExpired": false
  }'
```

### 2. 定向 / 增量种子扫描（传 `seedSubmissionIds`）

适用于只扫新增或编辑过的记忆（单次最多 1000 条，建议按 500 条分批）：

```bash
curl -sS -X POST "${MEM0_BASE_URL}/memories/similar-pairs" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MEM0_API_KEY}" \
  -d '{
    "merchantNo": "AT",
    "userId": "ANTENET_GLOBAL",
    "seedSubmissionIds": [10241, 10245, 10250],
    "topK": 8,
    "minScore": 0.85,
    "showExpired": false
  }'
```

### 3. 仅扫描规则层（L1–L3）

```bash
curl -sS -X POST "${MEM0_BASE_URL}/memories/similar-pairs" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MEM0_API_KEY}" \
  -d '{
    "merchantNo": "AT",
    "userId": "ANTENET_GLOBAL",
    "afterSubmissionId": 0,
    "seedPageSize": 500,
    "topK": 8,
    "minScore": 0.78,
    "layers": ["L1", "L2", "L3"],
    "showExpired": false
  }'
```

---

## 五、状态码与错误处理

| HTTP 状态码 | 触发场景 | ERP 处理建议 |
|---|---|---|
| `200` | 查询成功 | 正常解析 `results`、`seedCount`、`nextAfterSubmissionId`、`hasMore` |
| `400` / `422` | 参数非法（`merchantNo` 含空格、`seedSubmissionIds` 超 1000 或含 `<=0`/布尔值、`topK` 超 `[1,20]`、`minScore` 超 `[0.5,1.0]` 或 `NaN` 等） | 属于调用方参数错误，不重试 |
| `401` | 缺少或无效 `X-API-Key` | 检查配置 `agent.memory-submission.mem0.api-key`，不要回退到 `/search` |
| `403` | 当前 Key 非管理员角色 | 检查管理员权限或 `ADMIN_API_KEY`，不要回退到 `/search` |
| `404` / `405` | 旧版可能没有此路由，或将路径匹配到不支持 `POST` 的 `/memories/{memory_id}` | 确认请求地址和方法正确、服务端尚未发布本接口后，可回退到 `POST /search` 逐条召回 |
| `500` / `502` / `504` | 数据库超时（>30s）或服务异常 | 记录 `mem0Errors` 并降级跳过，不中断扫描主流程 |

---

## 六、ERP 对接注意事项

1. **终止条件看 `hasMore`，不要看 `results.isEmpty()`**：
   某页 500 条种子在 `minScore` 下可能命中 0 对，此时 `results=[]`、`seedCount=500`、`hasMore=true`、`nextAfterSubmissionId > cursor`，必须继续翻下一页；同时建议加 `if (nextAfter <= cursor) break;` 防异常死循环。
2. **跨页对称去重**：
   全库分页时，一对相似记录 `(A, B)` 可能在 A 所在页和 B 所在页各被命中一次。ERP 端按 `(leftId, rightId)` 归并去重并保留最大 `score` 即可（不会漏掉 HNSW 近似检索下的单向命中）。
3. **业务校验仍在 ERP 侧完成**：
   Mem0 存在异步同步延迟（已作废或权限变更的记录可能尚未从 Mem0 删除），ERP 拿到 `(leftId, rightId)` 后，仍需用本地生效集合过滤非生效记录、校验可见域交集、以及应用 `isEligibleConflictPair`。
4. **Java 游标拉取参考逻辑**：
   ```java
   long cursor = 0L;
   Map<PairKey, SimilarPair> merged = new LinkedHashMap<>();
   while (true) {
       SimilarPairsPage page = mem0.similarPairsPage(Merchant.AT, cursor, 500, topK, minScore);
       for (SimilarPair pair : page.results()) {
           merged.merge(PairKey.of(pair.leftId(), pair.rightId()), pair,
                   (a, b) -> a.score() >= b.score() ? a : b);
       }
       if (!page.hasMore()) {
           break;
       }
       if (page.nextAfterSubmissionId() <= cursor) {
           break; // 防御性中止
       }
       cursor = page.nextAfterSubmissionId();
   }
   ```
5. **分页与耗时**：
   - 建议从 `seedPageSize = 500` 开始，按 `hasMore` 串行翻页。过滤后剩余的候选越少，HNSW 可能需要扫描的行数越多。若单页频繁超时，先减小 `seedPageSize`。
   - 阈值参考（5,000 种子实测分布）：`>= 0.85` 约 445 对（性价比最高），`>= 0.92` 约 147 对（高度重复集中区），`0.78 ~ 0.85` 可按需仅对 L1–L3 规则层放宽。
