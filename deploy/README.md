# CES Pro 部署指南

本指南覆盖三种访问方式：

1. **同一局域网访问**（同一 Wi-Fi / 手机热点）
2. **公网临时链接**（Cloudflare Quick Tunnel，当前已部署）
3. **长期公网部署**（Render / Streamlit Community Cloud / 云服务器 + Docker）

---

## 0. 部署前需要准备什么

### 软件与运行环境

- Python **3.11+**，并安装 `requirements.txt`
- 项目目录：`CES_Pro/`
- 可写目录：`CES_Pro/results/`（报告、日志、图表）
- 若要使用 IQ-TREE：安装 IQ-TREE 2，并设置 `IQTREE_BIN` 或加入 `PATH`

当前机器已验证的解释器：

```text
C:\Users\lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe
```

当前工作区默认 `python` 是 Python 2.7，**不要使用它**。

### 网络与权限

| 方式 | 需要 |
|---|---|
| 局域网 | 两台电脑在同一 Wi-Fi/热点；Windows 防火墙放行 8501（需管理员） |
| Quick Tunnel | 本机保持开机联网；cloudflared；无需域名；链接临时 |
| Render/Streamlit Cloud | GitHub 仓库、平台账号、环境变量 |
| 云服务器 + 域名 | VPS、域名、DNS、HTTPS 反向代理、系统服务管理 |

### 安全与管理

- 公网部署必须设置 `CES_ACCESS_PASSWORD`。应用会在未认证时显示密码页。
- 不要把密码写入 Git、README、截图或日志。
- 局域网 HTTP 不加密；公网请使用 HTTPS（Cloudflare/Render/Caddy 均可提供）。
- 当前应用没有多用户账号隔离：所有访问者共享同一进程和 `results/` 目录。
- 上传的序列只保存在当前 Streamlit 会话中；报告文件会写入本机 `results/reports/`。
- 公网长期运行前应设置磁盘配额、并发限制和备份。

---

## 1. 当前已部署的公网链接

**URL：**

`https://springfield-julia-tissue-isp.trycloudflare.com`

- 方式：Cloudflare Quick Tunnel
- 入口进程：`cloudflared.exe`
- 上游：`http://127.0.0.1:8501`
- 访问密码：由部署者单独提供；不要在公开文档中记录
- 日志：`results/logs/cloudflared.err.log`
- 当前 URL 记录：`results/logs/public_url.txt`

> Quick Tunnel 是临时链接：本机关机、睡眠、断网、终止 `cloudflared` 或重启 Quick Tunnel 后，URL 会失效或改变。要长期固定域名，请使用第 3 节方案。

### 启动/重启当前方式

```powershell
cd C:\Users\lenovo\Documents\deepseek-harness\default-workspace\CES_Pro
$env:CES_ACCESS_PASSWORD = "你的强密码"
powershell -ExecutionPolicy Bypass -File .\deploy\start_public_tunnel.ps1
```

脚本会：

1. 启动 Streamlit（若尚未运行）；
2. 启动 cloudflared Quick Tunnel；
3. 等待并打印 `https://....trycloudflare.com`；
4. 把 URL 写入 `results/logs/public_url.txt`。

停止：

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\stop_services.ps1
```

---

## 2. 同一局域网访问

当前主机 IP（会随网络变化）：

`172.20.10.2`（手机热点网段，子网掩码 `/28`）

### 2.1 启动监听所有网卡

```powershell
cd C:\Users\lenovo\Documents\deepseek-harness\default-workspace\CES_Pro
$env:CES_ACCESS_PASSWORD = ""   # 局域网可留空；公网不要留空
powershell -ExecutionPolicy Bypass -File .\deploy\start_streamlit.ps1 -Port 8501
```

另一台电脑访问：

`http://172.20.10.2:8501`

### 2.2 防火墙（需要管理员）

当前会话没有管理员权限，Windows 防火墙未放行 8501；因此**局域网访问目前可能被阻止**。

以管理员身份打开 PowerShell，运行：

```powershell
cd C:\Users\lenovo\Documents\deepseek-harness\default-workspace\CES_Pro
powershell -ExecutionPolicy Bypass -File .\deploy\install_firewall_rule.ps1
```

或者手工：

```powershell
New-NetFirewallRule -DisplayName "CES Pro Streamlit 8501" `
  -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8501 -Profile Any
```

### 2.3 局域网限制

- 两台电脑必须连接同一个 Wi-Fi/热点。
- 手机热点可能启用“客户端隔离”，导致设备之间无法互访；此时用公网隧道。
- 主机睡眠/关机后链接失效。
- 不建议直接把 8501 暴露到公网；使用 Cloudflare/Render/Caddy 提供 HTTPS。

---

## 3. 长期公网部署（推荐用于正式分享）

### 方案 A：Render（最省事）

需要：GitHub 仓库、Render 账号。

1. 把 `CES_Pro/` 推送到 GitHub。
2. Render → New → Web Service → 选择仓库。
3. Build Command：

```bash
pip install -r requirements.txt
```

4. Start Command：

```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true --browser.gatherUsageStats false
```

5. 设置环境变量：

```text
CES_ACCESS_PASSWORD=<强随机密码>
```

6. Health Check Path：

```text
/_stcore/health
```

仓库中已提供 `render.yaml`，Render 可直接按 Blueprint 部署。

> 免费实例可能会休眠/冷启动；上传数据和内存状态不保证持久。正式科研使用建议付费实例或 VPS。

### 方案 B：Streamlit Community Cloud

详细逐步操作见 [streamlit_cloud.md](streamlit_cloud.md)。简要流程：

需要：GitHub 仓库、Streamlit 账号。

1. 将项目推送到 GitHub（不要提交 `.env`）。
2. https://share.streamlit.io/ → New app → 选择仓库和 `app.py`。
3. 在 Advanced settings 的 Secrets 中加入：

```toml
CES_ACCESS_PASSWORD = "你的强密码"
```

4. 应用优先读取环境变量 `CES_ACCESS_PASSWORD`，若不存在则回退到 `st.secrets["CES_ACCESS_PASSWORD"]`，因此 Community Cloud 的 Secrets 可以直接使用。

### 方案 C：VPS + Docker + HTTPS

需要：Linux VPS、域名、DNS、可选 Caddy/Nginx。

```bash
git clone <your-repo>
cd CES_Pro
export CES_ACCESS_PASSWORD='your-strong-password'
docker build -t ces-pro .
docker run -d --name ces-pro --restart unless-stopped \
  -p 127.0.0.1:8501:8501 \
  -e CES_ACCESS_PASSWORD \
  -v "$PWD/results:/app/results" \
  ces-pro
```

Caddy 反向代理示例（自动 HTTPS）：

```caddyfile
ces.example.com {
    reverse_proxy 127.0.0.1:8501
}
```

`Dockerfile` 已包含在项目根目录；`docker-compose.yml` 可按需添加。

### 方案 D：Windows 本机 + 固定域名 Cloudflare Tunnel

需要：Cloudflare 账号、自有域名、`cloudflared` 登录。

```powershell
cloudflared tunnel login
cloudflared tunnel create ces-pro
cloudflared tunnel route dns ces-pro ces.example.com
cloudflared tunnel run --url http://127.0.0.1:8501 ces-pro
```

这比 Quick Tunnel 稳定，但域名、DNS 和 Cloudflare 账号需要自行维护。

---

## 4. 开机自启 / 后台运行

### 当前方式：PowerShell 脚本 + 隐藏进程

`start_streamlit.ps1` 已使用 `Start-Process -WindowStyle Hidden`，关闭终端不会停止进程。

### 可选：Windows 登录自启

```powershell
schtasks /Create /TN "CES Pro Streamlit" /SC ONLOGON `
  /TR "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"C:\Users\lenovo\Documents\deepseek-harness\default-workspace\CES_Pro\deploy\start_streamlit.ps1\"" /F
```

- 这需要当前用户权限，通常不需要管理员。
- 登录后自动启动 Streamlit；不会自动启动 Quick Tunnel。
- 如果同时需要公网 URL，建议用固定域名 Cloudflare Tunnel 或 Render，而不是 Quick Tunnel。

### 查看/停止

```powershell
Get-Content .\results\logs\streamlit.err.log -Tail 50
Get-Content .\results\logs\cloudflared.err.log -Tail 50
powershell -ExecutionPolicy Bypass -File .\deploy\stop_services.ps1
```

---

## 5. 访问密码

应用在环境变量 `CES_ACCESS_PASSWORD` 或 `st.secrets["CES_ACCESS_PASSWORD"]` 存在时启用密码页：

- 未认证：只显示登录表单；
- 正确密码：进入应用；
- 密码错误：保持锁定；
- 不设置环境变量：不加密码（仅适合本机/受信局域网）。

密码使用常数时间比较，不写入日志。修改密码后必须重启 Streamlit 进程。

---

## 6. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 本机能开，其他电脑不能 | 防火墙/不同网段/热点隔离 | 管理员放行 8501；确认同一 Wi-Fi；必要时用隧道 |
| 公网 502/超时 | cloudflared 未注册或上游停止 | 看 `cloudflared.err.log`；确认 8501 正在监听 |
| 公网链接每天变化 | Quick Tunnel 特性 | 用固定域名 Tunnel / Render / VPS |
| 刷新后要重新输入密码 | 正常，密码验证在会话内 | 共享密码给使用者 |
| 应用很慢/被占满 | 免费实例或并发上传 | 限制访问、升级实例、加反向代理限流 |
| 报告文件冲突 | 多用户共享 `results/reports/` | 正式部署应加用户隔离或对象存储 |

---

## 7. 科学数据注意事项

- `data/demo_sequences.fasta` 是合成数据，公开部署也不能被解释为真实物种证据。
- 用户上传的真实数据仅在当前会话内处理；若需要保留，请自行下载报告或增加持久化存储。
- 公网共享密码不能替代数据合规审查；涉及未发表或敏感数据时，应部署在受控网络并启用更强认证。
