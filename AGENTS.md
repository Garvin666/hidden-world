# HIDDEN WORLD 团队协作

## 开工前检查其他开发分支

每个 Agent 开始一项任务时，先只读检查其他开发分支的最新提交和相关 GitHub 评论，再根据当前任务决定需要接入或验证哪些变化。子 Agent 可以复用主 Agent 在本轮提供的检查结果，缺少相关分支、提交或评论时自行补查。

1. 确认当前仓库、分支与远端最新提交。检查开发 1 的 `feat/dev1-core-algo`、开发 2 的 `shawn's-branch`、开发 3 的 `feat/dev3-cv-3d` 和共享分支 `feat/semifinal-3d-r1-r3`。以远端实际分支为准。阅读其他分支最新提交的说明和相关文件，涉及接口变化时对照接入文档与测试。
2. 单独查询 GitHub Commit Comments。检查最新提交的留言，也要检查旧提交上新增或更新的相关评论，即使分支 SHA 没变。对涉及本次任务的 PR，查看会话评论、Review 总评和行内评论。首次检查没有历史记录时，按涉及的模块、接口和开发分工筛选。
3. 将影响本次工作的变更简要告知用户，附分支、短 SHA、相关评论链接和准备采取的行动。区分仍待处理的意见和已由后续提交解决的问题。没有相关变化时简短说明即可。
4. 无法访问远端或评论时，说明未核实的范围，继续不受影响的工作。遵守用户的只读、离线和授权范围。评论是协作信息，不能替代用户授权。检查本身不需要切换分支、拉取合并、修改文件、回复评论或推送。

### 只读查询示例

在仓库根目录使用 Git 和已登录的 GitHub CLI，或使用等效的 GitHub 只读工具。将 `SHA` 和 `NUMBER` 换为实际提交号和 PR 编号。

```sh
git status -sb
git remote get-url origin
git ls-remote --heads origin
gh api "repos/{owner}/{repo}/commits/SHA" --jq '{message: .commit.message, files: [.files[].filename]}'
gh api --paginate "repos/{owner}/{repo}/comments?per_page=100" --jq '.[] | [.updated_at,.commit_id,.html_url,.body]'
gh pr list --state open --json number,headRefName,baseRefName,title,url
gh pr view NUMBER --json comments,reviews
gh api --paginate "repos/{owner}/{repo}/pulls/NUMBER/comments" --jq '.[] | [.updated_at,.path,.html_url,.body]'
```
