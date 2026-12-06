# 用 Streamlit Community Cloud 长期部署（推荐先做这个）

适合：个人模拟训练、无需自己维护服务器、希望有一个**不依赖自己电脑开机**的固定网址。

免费版特点：

- 网址固定：`https://<app-name>.streamlit.app`
- 电脑关机也能访问（应用运行在 Streamlit 云端）
- 长时间无访问会休眠，下一次打开自动唤醒，首次可能要等几十秒
- 免费额度/资源有限，不承诺 SLA
- 文件系统是临时的：上传数据不会永久保存，报告应下载保存
- IQ-TREE 不可用；应用会使用内置 NJ 回退

---

## 1. 确认仓库结构

Streamlit Community Cloud 最稳妥的目录结构是**项目根目录直接包含**：

```text
app.py
requirements.txt
runtime.txt
.streamlit/config.toml
core/
analysis/
visualization/
ui/
data/
...
```

如果你的 GitHub 仓库根目录下是 `CES_Pro/` 文件夹，而不是项目文件本身，有两个选择：

1. 把 `CES_Pro/` 里的内容移动到仓库根目录（推荐）；
2. 部署时 Main file path 填 `CES_Pro/app.py`，但依赖安装可能找不到 `CES_Pro/requirements.txt`，需要在仓库根目录再放一份 `requirements.txt`。

本项目已经提供可直接上传的 `CES_Pro_streamlit_cloud.zip`（在 `dist/` 中），解压后的内容就是仓库根目录结构。

---

## 2. 上传到 GitHub

### 方式 A：GitHub Desktop（推荐，操作最简单）

1. 安装 GitHub Desktop 并登录。
2. Clone 你已有的仓库到本地。
3. 解压 `CES_Pro_streamlit_cloud.zip`。
4. 把解压出的 `app.py`、`requirements.txt`、`core/`、`analysis/`、`ui/` 等全部复制到仓库根目录。
5. 确认根目录能看到 `app.py` 和 `requirements.txt`。
6. 在 GitHub Desktop 中填写 commit message，例如 `deploy CES Pro`，点击 **Commit to main**，再点击 **Push origin**。

### 方式 B：GitHub 网页上传

1. 打开仓库，点击 **Add file → Upload files**。
2. 把解压后的所有文件和文件夹拖进去。
3. 确认 `app.py` 在仓库根目录。
4. Commit changes。

不要上传：

- `.venv/`
- `results/logs/`
- `results/reports/`
- `.env`
- 包含密码的截图或文本

`.gitignore` 已经排除这些内容。

---

## 3. 创建 Streamlit Cloud App

1. 打开 https://share.streamlit.io/
2. 用 GitHub 登录。
3. 点击 **New app**。
4. 选择：
   - Repository：你的仓库
   - Branch：`main`
   - Main file path：`app.py`（若项目在子目录则 `CES_Pro/app.py`）
5. 打开 **Advanced settings**：
   - Python version：`3.12`
   - Secrets：

```toml
CES_ACCESS_PASSWORD = "换成一个新的强密码"
```

6. 点击 **Deploy**。
7. 首次构建会安装 NumPy/SciPy/Biopython/Streamlit 等依赖，通常需要几分钟。

成功后你会得到固定网址：

```text
https://<app-name>.streamlit.app
```

手机、平板、其他电脑都可以直接打开。

---

## 4. 更新网站

以后修改代码后，只要 push 到 GitHub 的 `main` 分支，Streamlit Cloud 会自动重新部署。

```bash
git add .
git commit -m "update"
git push origin main
```

如果没有本地 Git，用 GitHub Desktop 或网页上传同样可以触发更新。

---

## 5. 休眠与“稳定”的边界

Streamlit Community Cloud 免费版：

- 网址稳定，不依赖你的电脑；
- 但长时间无人访问会休眠；
- 再次访问会自动唤醒，首屏可能需要等待；
- 不适合要求 24×7 秒级响应的正式服务。

如果你的“稳定”要求是：**随时打开、无需等待冷启动、固定域名、完整 IQ-TREE**，请使用 VPS 或付费 Render/Railway 实例。

---

## 6. 数据与报告

- 上传的序列只在当前 Streamlit 会话中处理；
- 报告 PDF/JSON/CSV 点击下载后才会保存在你的电脑；
- 云端临时目录不能当作长期数据库；
- 若需要长期保存每次训练结果，使用 VPS + 挂载磁盘，或把结果保存到对象存储。

应用优先使用 `CES_RESULTS_DIR` 环境变量；未设置时会自动选择可写目录，云端只读/临时文件系统不会导致页面直接崩溃。

---

## 7. 常见失败原因

| 问题 | 处理 |
|---|---|
| 构建失败 `requirements.txt not found` | 把 requirements.txt 放到仓库根目录，或把项目内容放到根目录 |
| `ModuleNotFoundError: core` | Main file 必须在项目根目录，且 `core/` 与 `app.py` 同级 |
| 打开后要求密码但不知道密码 | 在 Streamlit Cloud → App settings → Secrets 修改 `CES_ACCESS_PASSWORD` 后重启 |
| 应用休眠 | 正常；重新访问会唤醒，免费版无法保证常驻 |
| 报告导出失败 | 云端文件系统可能只读；已加入临时目录回退，仍失败请用 VPS/本地 |
| 中文 PDF 乱码 | ReportLab 使用 STSong-Light CID 字体；若平台缺少 CID 支持，可改为本地导出或安装字体 |
| IQ-TREE 按钮不可用 | Community Cloud 没有 IQ-TREE 二进制；使用 NJ，或部署到装好 IQ-TREE 的 VPS |
