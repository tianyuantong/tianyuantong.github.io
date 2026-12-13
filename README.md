# 个人博客（Astro + Fuwari）

基于 [Astro](https://astro.build/) 与 [Fuwari](https://github.com/saicaca/fuwari) 搭建的个人博客源码，支持全文搜索（Pagefind）、KaTeX 数学公式、Mermaid 流程图（跟随亮暗模式自动切换）与 GitHub Actions 自动部署。

## 核心文件清单

- `src/config.ts` 保存博客名称、作者信息和页脚链接。
- `src/styles/cabin.css` 控制站点配色和布局，`src/styles/reading.css` 控制文章排版。
- `src/pages/demos.astro` 管理图解目录。断电演练在 `src/pages/demos/failover.astro`。
- `public/demos/` 保留原有图解链接。分步讲解共用 `guide.js`，页面样式共用 `cabin.css`。
- `astro.config.mjs`：站点根域名（`site`）、子路径（`base`）与 Markdown / 代码高亮插件配置。
- `src/assets/images/`：首页顶部横幅（`banner.jpg`）与个人头像（`avatar.jpg`）。
- `src/content/posts/`：全部博客文章（Markdown 格式，支持在 Obsidian 中直接编辑）。
- `src/content/spec/about.md`：「关于」页面正文。
- `src/plugins/remark-mermaid.mjs`：将 `mermaid` 代码块转换为可随亮暗主题重绘的矢量图。
- `.github/workflows/deploy.yml`：推送 `main` 分支后自动构建并发布至 GitHub Pages。

## 本地写作与预览

进入博客目录后执行以下命令：

```bash
cd ~/agent/workspace/项目/blog

# 新建一篇文章（自动生成到 src/content/posts/ 下）
pnpm new-post my-first-note

# 启动开发服务器（支持热更新，默认 http://localhost:4321）
pnpm dev

# 构建生产静态产物与本地搜索索引并预览（可验证搜索框）
pnpm build && pnpm preview
```

## 首次上线到 GitHub Pages

1. 在 GitHub 新建公开仓库 `tianyuantong.github.io`（若换用其他仓库名如 `blog`，需将 `astro.config.mjs` 中的 `base` 改为 `"/blog"`）。
2. 在仓库页面打开 **Settings -> Pages -> Build and deployment**，将 **Source** 设为 **GitHub Actions**。
3. 在本地终端提交并推送到远端：

```bash
cd ~/agent/workspace/项目/blog
git add .
git commit -m "chore: initialize personal blog with Astro and Fuwari"
git remote add origin https://github.com/tianyuantong/tianyuantong.github.io.git
git push -u origin main
```
