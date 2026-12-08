import type {
	ExpressiveCodeConfig,
	LicenseConfig,
	NavBarConfig,
	ProfileConfig,
	SiteConfig,
} from "./types/config";
import { LinkPreset } from "./types/config";

export const siteConfig: SiteConfig = {
	title: "远垌的木屋",
	subtitle: "技术笔记与日常随笔",
	lang: "zh_CN",
	themeColor: {
		hue: 205, // 青蓝色调（0~360 可随时调整，访客也可点右上角调色盘预览）
		fixed: false,
	},
	banner: {
		enable: true,
		src: "assets/images/banner.jpg",
		position: "center",
		credit: {
			enable: false,
			text: "",
			url: "",
		},
	},
	toc: {
		enable: true,
		depth: 3,
	},
	favicon: [],
};

export const navBarConfig: NavBarConfig = {
	links: [
		LinkPreset.Home,
		LinkPreset.Archive,
		{
			name: "交互图解",
			url: "/demos/",
		},
		LinkPreset.About,
		{
			name: "GitHub",
			url: "https://github.com/tianyuantong",
			external: true,
		},
	],
};

export const profileConfig: ProfileConfig = {
	avatar: "assets/images/avatar.jpg",
	name: "远垌",
	bio: "拆解系统与推理引擎，也记点日常、读书与旅途。",
	links: [
		{
			name: "GitHub",
			icon: "fa6-brands:github",
			url: "https://github.com/tianyuantong",
		},
		{
			name: "RSS",
			icon: "fa6-solid:rss",
			url: "/rss.xml",
		},
		// 如需添加知乎或邮箱，取消下方注释并填入地址即可：
		// {
		// 	name: "Email",
		// 	icon: "fa6-solid:envelope",
		// 	url: "mailto:your-email@example.com",
		// },
	],
};

export const licenseConfig: LicenseConfig = {
	enable: true,
	name: "CC BY-NC-SA 4.0",
	url: "https://creativecommons.org/licenses/by-nc-sa/4.0/",
};

export const expressiveCodeConfig: ExpressiveCodeConfig = {
	theme: "github-dark",
};
