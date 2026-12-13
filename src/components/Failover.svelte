<script lang="ts">
	import MachineRoom from "./MachineRoom.svelte";
	let { caption }: { caption: string } = $props();
	const moments=[
 {name:"断电前",title:"为什么故意留一台不通？",text: "那天，我们用两台虚拟机去试同一个报送入口。防火墙只给 A 放了行。", focus:"A 能通，B 不通。", tail:"这时，机房里的甲和乙都在转发流量。",next:"关掉设备甲",first:"能通",second:"不通"},
 {name:"关掉甲",title:"甲的灯灭了，乙接手了",text: "甲和乙原本一起把流量送去做安全检查。现在只剩乙了。再测一遍，", focus:"如果两台都通了，这场演练算过了吗？", tail:"",next:"看两台虚拟机的结果",first:"测试中",second:"测试中"},
 {name:"核对结果",title:"幸好，B 还是不通",text: "A 还通，说明入口还在。", focus:"要是 B 也通了，我反倒得去查防火墙。", tail:"不过，换成一笔已经提交的报送业务，它到底办成了没有？",next:"再演示一遍",first:"仍然能通",second:"仍然不通"}
];

	let phase = $state(0);
	const step = $derived(moments[phase]);
</script>

<div class="exhibit">
	<figure><MachineRoom {phase}/></figure>
	<div class="aside">
		<div class="index">
			<span class="segs">{#each moments as _,i}<i class:on={i<=phase}></i>{/each}</span>
			0{phase+1} / 03　{step.name}
		</div>
		<div aria-live="polite" aria-atomic="true">
			{#key phase}
				<div class="reveal">
					<h2>{step.title}</h2>
					<p class="words">{step.text}<strong>{step.focus}</strong>{step.tail}</p>
					<div class="stat">
						<div>虚拟机 A <b class:neutral={phase===1}>{step.first}</b></div>
						<div>虚拟机 B <b class:neutral={phase===1} class:off={phase!==1}>{step.second}</b></div>
					</div>
				</div>
			{/key}
		</div>
		<div class="act">
			<button class="primary" onclick={()=>phase=(phase+1)%moments.length}>
				{step.next}<span aria-hidden="true" class="arrow">{phase===2?"↺":"→"}</span>
			</button>
			{#if phase>0}<button class="back" onclick={()=>phase--}>上一步</button>{/if}
		</div>
	</div>
</div>
<p class="footnote">{caption}</p>
