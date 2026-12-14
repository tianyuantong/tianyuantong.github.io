const captions = {
	source: [
		[
			"先把两句话一起交给模型",
			"在 Python 里调用一次 generate，传进去两个问题。一个只想问吃什么，另一个想让模型写首诗。",
			"给请求编号",
		],
		[
			"模型怎么知道谁是谁？",
			"引擎把每句话转成一串编号，再单独给这条请求编个号。每条请求都带着自己的输入、已经写出的内容和当前状态。",
			"看这一轮选谁",
		],
		[
			"轮到谁上卡？",
			"调度器先看还有多少可用的缓存，再决定这一轮能接下哪些请求。这里假设空间足够，两条都选上了。",
			"把输入送上显卡",
		],
		[
			"先各写一个词",
			"这一轮先读完输入，模型给出下一个词的候选。假设两句分别选中了「吃」和「松」。下一轮就可以接着往下写。",
			"看看谁先写完",
		],
		[
			"一个写完，一个继续",
			"第一条先写完，调度器把它从运行队列移走，释放它占用的缓存块。另一条请求还在继续写诗。",
			"收回这批答案",
		],
		[
			"为什么吃面也得等？",
			"吃什么早就有了答案，但这次调用要等整批写完才返回。引擎按请求编号排好顺序，再把两份答案一起交回去。",
			"再跑一批",
		],
	],
	rack: [
		[
			"先看两座机房",
			"把一个应用放在左边的机房。整座机房停电时，右边的机器能不能接手？先看看它的数据放在哪里。",
			"找到它的磁盘",
		],
		[
			"计算和磁盘分开了",
			"宿主机负责跑程序，磁盘由存储设备提供。换台机器能接回原来的盘，靠的是存储和连接它的网络都还在。",
			"看看谁会一起掉线",
		],
		[
			"两组主机也会一起停",
			"在这套部署里，一个区域对应一座机房，里面还划了几个可用区。两台机器即使分在不同的区，也可能共用一条出路。",
			"沿着请求走一遍",
		],
		[
			"为什么要过两道墙？",
			"看跨区的那条线。请求离开源网络要查一次，进入对端还要再查一次。源端配完了，对端的规则也要对得上。",
			"找谁管这些配置",
		],
		[
			"谁在下发配置？",
			"日常操作从云管平台发起。真正处理业务请求的是下面的网络和应用。新应用要找旧系统时，还得经过负责协议转换的网关。",
			"回到业务系统",
		],
		[
			"租户看到的是哪一层？",
			"你申请到的是一个项目里的资源。顺着图往下找，才能知道它连着哪张网、跑在哪台主机、落在哪座机房。",
			"再走一遍",
		],
	],
	model: [
		[
			"先看一层在做什么",
			"读一个新词时，模型会取出前面留下的键和值。先从 Qwen3 的一层开始，再看把同样的过程重复很多层，要留下多少数据。",
			"把计算拆开",
		],
		[
			"读输入和写答案",
			"左边先把输入读一遍，右边接着生成。留意两边处理的位置，哪些词需要一路走到底？",
			"看哪些专家在工作",
		],
		[
			"只叫来用得上的专家",
			"图里深绿色的格子是这次选中的专家。每个词只用到部分专家，换一个词，选中的格子也可能不同。",
			"看看还能放在哪儿",
		],
		[
			"把常用片段查出来",
			"有些记忆可以放到一张表里，按词的组合去查。表挪到主机内存之后，又多了一道题，查到的数据能及时送回显卡吗？",
			"看哪些层要记住全文",
		],
		[
			"哪些层保留完整历史？",
			"顺着图找出保留长距离信息的层，再看其余层各自能回看多远。两种范围合起来决定了要存多少数据。",
			"对照两套架构",
		],
		[
			"把两座塔放回一起",
			"从输入往上走，分别数一数每个位置经历了多少层计算，又在哪些地方留下了缓存。",
			"再比一次",
		],
	],
	pair: [
		[
			"两张卡怎么分工？",
			"左边的卡读输入，右边的卡接着生成。第一张卡算好的缓存要交给第二张，交接期间，右边手头还有别人的请求。",
			"重现停顿",
		],
		[
			"后面那张卡在等什么？",
			"修复前，负责生成的线程要去另一张卡上取零散的数据。搬运请求一旦被卡住，下一轮生成也得跟着等。",
			"改由前一张卡送过去",
		],
		[
			"先把零散的块排好",
			"让读输入的线程先把缓存打成连续的一包，再整批送走。这样生成线程就不用为了取数据，反复回到另一张卡。",
			"给数据留个位置",
		],
		[
			"送得太快怎么办？",
			"把接收缓冲区想成一排循环使用的空位。前一包还没被读完，这个位置就不能再写。没有空位时，发送方要等。",
			"看接收方怎么读",
		],
		[
			"到了再取，取完再还",
			"数据传完会发一个信号。接收方等到信号才解包，读完再把空位还给发送方。",
			"把两次交接放在一起",
		],
		[
			"这次，谁还得等？",
			"现在由第一张卡主动发送，第二张卡可以先忙手里的任务。缓冲区满了，第一张卡仍然得等。这时等待发生在发送端。",
			"再看一次",
		],
	],
	draft: [
		[
			"先给草稿留位置",
			"猜出来的词也要占显存。开始这一轮前，先确认缓存里还有空位，免得写到一半才发现放不下。",
			"让小模型起草",
		],
		[
			"后一个词依赖前一个词",
			"小模型先给出候选。沿着箭头读过去，看看前面选出的词怎样影响后面的选择。",
			"决定要验几个词",
		],
		[
			"每条草稿都要验到底吗？",
			"越往后，连续猜对的机会通常越小。给把握大的请求多留几个位置，把握小的就少验几个。",
			"交给大模型",
		],
		[
			"一次检查一排候选",
			"大模型同时计算多个位置的分布。这一轮只检查前四个候选。第三个没过，后一个还要留吗？",
			"看看第一个错在哪儿",
		],
		[
			"猜错之后，退到哪里？",
			"从左到右检查。遇到第一个被拒绝的词，后面依赖它的草稿也作废。把有效长度退回去，下一轮再覆盖旧内容。",
			"把整轮连起来",
		],
		[
			"到底省下了什么？",
			"少跑了几次大模型，也多出了写草稿和验证的时间。要判断划不划算，得看同样长的时间里，最后留下多少个词。",
			"再走一轮",
		],
	],
};
const sea = "#147366",
	ink = "#25423c",
	ochre = "#ac592b",
	clay = "#af4c37",
	gray = "#607570";
const times = (n, render) => Array.from({ length: n }, (_, i) => render(i)).join("");
const word = (x, y, text, color = ink, size = 23) =>
	`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="600" text-anchor="middle">${text}</text>`;
const place = (x, y, children, scale = 1) =>
	`<g transform="translate(${x} ${y}) scale(${scale})">${children}</g>`;
function path(d, color = sea, active = true) {
	return `<path d="${d}" stroke="${color}" stroke-width="5" stroke-linecap="round" fill="none" ${active ? "" : 'stroke-dasharray="6 11"'}/>
	${active ? `<circle r="8" fill="#ffb23c" stroke="white" stroke-width="3" class="flow-dot"><animateMotion path="${d}" dur="2.4s" repeatCount="2" fill="freeze"/></circle>` : ""}`;
}
function server(x, y, disks = false) {
	return place(
		x,
		y,
		`<ellipse cx="58" cy="161" rx="89" ry="15" fill="#395452" opacity=".13"/>
	<path d="M0 15 33 0 118 11 84 29Z" fill="#fffff8" stroke="#728f8c"/>
	<path d="M84 29 118 11V145L84 165Z" fill="#8ba9ac"/>
	<path d="M90 34 111 22V140L90 151Z" fill="#66848c"/>
	<g transform="matrix(1 .16 0 1 0 15)">
	<rect width="84" height="136" rx="4" fill="#c6d5cf" stroke="#617e86"/>
	<rect x="6" y="5" width="72" height="126" rx="2" fill="#26434b"/>
	${times(8, (i) =>
		place(
			9,
			8 + i * 15,
			`<rect width="66" height="12" rx="2" fill="${i ? "#5c7780" : sea}"/>
	<path d="M4 6H47" stroke="#a9c4c6" stroke-width="7" stroke-dasharray="${disks ? "8 2" : "2 2"}"/>
	<circle cx="55" cy="6" r="2" fill="#b2fbd1"/><circle cx="61" cy="6" r="2" fill="#ffce80"/>`,
		),
	)}
	</g>`,
	);
}
function cloud(i) {
	const labels = ["机房甲", "计算和存储", "共用的出口", "两次安全检查", "云管平台", "业务项目"];
	const center = [
		"两座机房之间的连接",
		"存储网络",
		"同一机房的两组主机",
		"源端放行　　对端放行",
		"管理指令",
		"项目里的资源",
	][i];
	const multi = i === 0;
	const span = multi ? 300 : 672;
	const floor = `<path d="M0 38 73 0 ${span} 34 ${span - 70} 82 0 51Z" fill="#aac6bd"/>
	<path d="M0 38 73 0 ${span} 25 ${span - 70} 69Z" fill="#d2e4da" stroke="#9cbbac"/>`;
	const line = multi ? "M188 280L334 320L539 280" : "M175 284 Q360 345 544 284";
	const node = (x, label, shade) =>
		place(
			x,
			300,
			`<path d="M-25-21H25V1Q22 21 0 30Q-22 21-25 1Z" fill="${shade}" stroke="white" stroke-width="4"/>
	<path d="M-11 0 -2 9 12-9" fill="none" stroke="white" stroke-width="4"/>${word(0, -40, label, shade, 19)}`,
		);
	return (
		place(30, 250, floor) +
		(multi ? place(390, 250, floor) : "") +
		server(110, 120) +
		server(470, 120, i === 1) +
		path(line, i === 1 ? ochre : sea) +
		(i === 3 ? node(276, "源端", ochre) + node(437, "对端", sea) : "") +
		(i >= 4 || i === 2
			? path("M172 123 Q192 68 357 68 T540 123", ochre, i >= 4) +
				place(
					251,
					34,
					`<rect width="218" height="62" rx="13" fill="#ffedc7" stroke="#c28a4b"/>${word(109, 39, labels[i], ochre)}`,
				)
			: word(163, 86, i === 1 ? "宿主机" : multi ? "机房甲" : "源网络") +
				word(527, 86, i === 1 ? "共享磁盘" : multi ? "机房乙" : "目的网络")) +
		word(360, 385, center, sea, 23)
	);
}
function board(x, y, name, shade) {
	return place(
		x,
		y,
		`<ellipse cx="97" cy="139" rx="105" ry="15" fill="#193e36" opacity=".13"/>
	<path d="M0 33 40 8 206 33V123L162 150 0 128Z" fill="#38594f"/>
	<path d="M0 33 40 8 206 33 162 62Z" fill="${shade}"/>
	<path d="M161 62 206 33V123L161 150Z" fill="#274b4a"/>
	<g transform="matrix(1 .14 0 1 0 33)">
	<rect x="2" y="2" width="158" height="89" rx="8" fill="#507169"/>
	<path d="M19 95H140" stroke="#daa04c" stroke-width="9" stroke-dasharray="5 2"/>
	${times(2, (j) =>
		place(
			44 + j * 75,
			45,
			`<circle r="33" fill="#2b4349" stroke="#8daaaa" stroke-width="2"/>
	${times(9, (k) => `<path transform="rotate(${40 * k})" d="M0 0 Q-25-26 0-28L8-12Z" fill="#839a9d"/>`)}
	<circle r="10" fill="#c9d6c9"/>`,
		),
	)}
	</g>${word(99, -21, name, ink, 22)}`,
	);
}
function pair(i) {
	const blocked = i === 1;
	const shade = blocked ? clay : sea;
	const title = [
		"缓存从左边交给右边",
		"搬运卡住，右边还在等",
		"散块先打包，再发过去",
		"写入前要等空位",
		"收到信号，再读缓存",
		"两边可以继续各自的计算",
	][i];
	return (
		board(34, 119, "读入提示词", "#8fc8b8") +
		board(480, 119, "生成下一个词", "#e7bb7b") +
		path(blocked ? "M228 201 H345" : "M228 201 H489", shade) +
		(blocked ? word(366, 213, "×", clay, 54) : "") +
		place(
			276,
			135,
			times(
				5,
				(j) =>
					`<rect x="${j * 34}" y="${i === 0 || blocked ? (j % 2) * 15 : 0}" width="26" height="32" rx="5" fill="${j > 2 && i === 3 ? "#fbfaf4" : j === 4 && i === 4 ? "#efae60" : shade}" stroke="${shade}" stroke-width="2"/>`,
			),
		) +
		word(358, 96, blocked ? "等待" : i === 3 ? "环形缓冲区" : "缓存", shade, 21) +
		(i >= 3
			? path("M577 285 Q577 325 533 325H172Q125 325 125 285", ochre, i >= 4) +
				word(358, 308, "读完归还", ochre, 19)
			: "") +
		word(360, 385, title, shade)
	);
}
function draft(i) {
	const labels = [
		"预留空位",
		"生成草稿",
		"挑出要验证的位置",
		"大模型同时检查",
		"只保留连续通过的部分",
		"从确认过的地方继续写",
	];
	const caption = [
		"先留够空间",
		"这些字还没有确认",
		"少验一个，把位置留给别的请求",
		"第三个候选没有通过",
		"把有效长度退到第二格",
		"填上新词，再开下一轮",
	][i];
	const tokens = ["今", "天", "下", "雪", "了"];
	const tile = (j, active) => {
		const reject = i === 3 && j === 2;
		const shade = reject ? clay : active ? sea : gray;
		const fill = reject ? "#f6d5c1" : active ? "#c2e3d3" : "#f8faf1";
		const value =
			i === 0 || (i === 4 && j >= 2) || (i === 5 && j > 2) ? "" : i === 5 && j === 2 ? "晴" : tokens[j];
		return place(
			82 + j * 115,
			145,
			`<rect y="8" width="92" height="105" rx="12" fill="${shade}" opacity=".35"/>
		<rect width="92" height="105" rx="12" fill="${fill}" stroke="${shade}" stroke-width="2" ${active ? "" : 'stroke-dasharray="8 7"'}/>
		${word(46, 69, value, shade, 43)}
		${word(46, 146, reject ? "×" : active && i >= 3 ? "✓" : String(j + 1), shade, 25)}`,
		);
	};
	return (
		word(360, 67, labels[i], ink, 27) +
		times(5, (j) => tile(j, j < [0, 5, 4, 2, 2, 3][i])) +
		path("M92 108H" + [533, 624, 516, 510, 279, 393][i], i === 3 ? ochre : sea) +
		word(360, 364, caption[i], sea, 22)
	);
}
function model(i) {
	const stack = (x, n, shade) =>
		times(n, (j) =>
			place(
				x,
				285 - j * 34,
				`<path d="M0 0 88-24 205-6 116 25Z" fill="${shade}" stroke="#fbfaf4" stroke-width="2"/>
	<path d="M0 0 116 25 205-6V7L116 39 0 14Z" fill="${shade}" opacity=".7"/>`,
			),
		);
	const title = [
		"每层都保存历史记录",
		"读入和生成分开",
		"只激活一部分专家",
		"把一部分记忆放到主机上",
		"长距离信息只在部分层保留",
		"两种缓存布局",
	][i];
	return (
		stack(99, 6, "#6ba69b") +
		(i === 0 ? word(518, 72, "每一层都存", sea, 22) : stack(416, 4, "#dc9b56")) +
		path(i === 0 ? "M200 336V56" : "M200 336V80Q200 52 247 52H447Q511 52 511 84V127", sea) +
		(i === 0 ? times(6, (j) =>
			place(0, 282 - j * 34,
				'<path d="M306 0H460" stroke="#70a896" stroke-dasharray="5 6" stroke-width="2"/>' +
				'<rect x="463" y="-14" width="114" height="28" rx="6" fill="#c8e4d8"/>' +
				word(520, 7, "键和值", ink, 21))) : "") +
		(i === 2
			? times(5, (j) =>
					place(
						385 + j * 53,
						102,
						`<rect width="43" height="24" rx="5" stroke="${sea}" fill="${j === 1 || j === 3 ? sea : "#fffdf6"}"/>`,
					),
				)
			: "") +
		(i === 3 ? word(519, 110, "主机内存", ochre, 23) : "") +
		(i >= 4
			? times(
					6,
					(j) =>
						`<circle cx="88" cy="${291 - j * 34}" r="7" fill="${sea}"/><circle cx="633" cy="${291 - j * 34}" r="7" fill="${j % 3 === 0 ? ochre : "#cfdbd5"}"/>`,
				)
			: "") +
		(i === 1 ? word(191, 99, "读输入", sea, 22) + word(511, 154, "写回答", ochre, 22) : "") +
		(i >= 4 ? word(179, 89, "每层保留", sea, 22) + word(527, 89, "部分层保留", ochre, 22) : "") +
		word(360, 382, title, ink, 23)
	);
}

function source(i) {
	const items = ["今晚吃什么？", "写一句关于木屋的诗。"];
	const results = ["吃面。", "松间一盏灯。"];
	const labels = [
		"传给 generate 的两句话",
		"排队时各自带上编号",
		"调度器选出这一轮的请求",
		"显卡给每条请求算出下一个词",
		"短回答先写完，长回答继续",
		"按输入顺序交还两个答案",
	];
	const card = (n, y) =>
		place(
			92,
			y,
			`<rect y="6" width="535" height="106" rx="14" fill="#263e3b" opacity=".12"/>
 <rect width="535" height="106" rx="14" fill="#fffef8" stroke="#a2b5ab"/>
 <path d="M14 0H521Q535 0 535 14V29H0V14Q0 0 14 0" fill="${n ? "#f6daae" : "#b6dacf"}"/>
 ${times(3, (t) => `<circle cx="${18 + t * 15}" cy="14" r="4" fill="${n ? ochre : sea}"/>`)}
 ${word(79, 77, i === 0 ? "输入" : i === 5 ? "返回" : "编号 " + (n + 1), n ? ochre : sea, 22)}
 ${word(289, 77, i === 5 || (i === 4 && n === 0) ? results[n] : i === 4 ? "松间一盏…" : items[n], ink, 25)}
 ${i === 1 || i === 2 || i === 4 ? word(477, 76, i === 1 ? "排队" : i === 2 ? "已选" : n ? "续写" : "完成", n ? ochre : sea, 20) : ""}
 ${i === 3 ? place(438, 44, `<rect width="76" height="47" rx="8" fill="#ffedc7"/>${word(38, 31, n ? "松" : "吃", ochre, 25)}`) : ""}`,
		);
	return (
		word(360, 53, labels[i], ink, 26) +
		card(0, 85) +
		card(1, 228) +
		path("M127 385H" + (127 + i * 93), sea, i > 0) +
		times(
			6,
			(j) =>
				`<circle cx="${127 + j * 93}" cy="385" r="10" fill="${j <= i ? sea : "#c5d5cb"}" stroke="#fffef8" stroke-width="3"/>`,
		)
	);
}
const pictures = { source, rack: cloud, pair, draft, model };
const kind = document.body.dataset.guide;
const scenes = captions[kind];
const stage = document.querySelector(".guide-visual");
const next = document.querySelector(".guide-next");
const back = document.querySelector(".guide-back");
const copy = document.querySelector(".guide-copy");
const sourceLink = document.querySelector(".source-link");
const references =
	sourceLink && JSON.parse(document.querySelector("#archify-source-evidence-data").textContent).nodes;
const snippets = [
	["offlineCaller", 0],
	["sequenceState", 0],
	["scheduler", 1],
	["rank0Runner", 2],
	["scheduler", 2],
	["finalResult", 0],
];
const diagram = document.querySelector(".canvas-detail");
let page = 0;
function render() {
	const [title, body, action] = scenes[page];
	stage.innerHTML = pictures[kind](page);
	if (diagram) {
		diagram.dataset.step = page + 1;
		diagram.dispatchEvent(new Event("guide-step"));
	}
	if (sourceLink) {
		const [node, index] = snippets[page];
		const code = references[node][index];
		sourceLink.href = code.href;
		sourceLink.textContent = "读源码　" + code.path.split("/").pop() + " · L" + code.line + " ↗";
	}
	stage.setAttribute("aria-label", title + "。" + body);
	copy.innerHTML = `<div class="cabin-index">0${page + 1}　/　0${scenes.length}</div><h2>${title}</h2><p>${body}</p>`;
	next.textContent = action + (page === scenes.length - 1 ? "　↺" : "　→");
	back.hidden = page === 0;
}
next.addEventListener("click", () => {
	page = (page + 1) % scenes.length;
	render();
});
back.addEventListener("click", () => {
	page--;
	render();
});
render();
