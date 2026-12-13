<script lang="ts">
	import { onMount, tick } from "svelte";

	let { compact = false, phase = 0 } = $props();
	const teal = "#008274", rust = "#c24c2d";
	let mobile = $state(false);
	let pulse = $state<SVGAnimateMotionElement>();
	onMount(() => {
		const media = window.matchMedia("(max-width: 650px)");
		const update = () => mobile = !compact && media.matches;
		update();
		media.addEventListener("change", update);
		return () => media.removeEventListener("change", update);
	});
	async function followPacket(_step: number, _mobile:boolean) {
		await tick();
		if (compact || !pulse || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
		pulse.beginElement();
		pulse.parentElement?.animate([{ opacity: 1 }, { opacity: 1, offset: .92 }, { opacity: 0 }], 1650);
	}
	$effect(() => { followPacket(phase, mobile); });
	const cut = $derived(phase > 0);
	const verify = $derived(phase === 2);
	const a = $derived(mobile?"M84 267L142 282Q151 285 157 276L196 221Q201 212 212 219L310 293Q316 298 328 295L414 270":"M214 388L317 401Q325 403 332 395L392 320Q405 297 425 317L600 460Q615 471 631 465L788 400");
	const b = $derived(mobile?"M84 267L142 282Q151 285 166 282L288 248Q302 243 308 258L324 285Q328 295 337 293L414 270":"M214 388L317 401Q325 403 340 401L548 350Q578 344 586 381L610 450Q615 471 636 463L788 400");
	const pin = $derived(mobile?[221,135]:[443,175]);
</script>

{#snippet plant(x: number, y: number, scale: number)}
<g transform={'translate('+x+' '+y+') scale('+scale+')'}>
 <ellipse cx="1" cy="4" rx="26" ry="7" fill="#43615b" opacity=".24" filter="url(#blur)"/>
 <path d="M-20-31H20L15 0Q0 8-15 0Z" fill="url(#pot)"/><ellipse cy="-30" rx="20" ry="7" fill="#754930" stroke="#e68e5b" stroke-width="4"/>
 {#each [-72,-42,-22,4,31,49,78] as a,j}<g transform={'translate(0 -29) rotate('+a+') scale('+(j%2===1 ? .83 : 1)+')'}><path d="M0 0Q-21-19 1-48Q12-41 10-22T0 0" fill={j%2?"#4d9272":"url(#leaf)"}/><path d="M0 0 1-40" stroke="#accc83" stroke-width="1.2"/></g>{/each}
 </g>
{/snippet}

{#snippet rack(x: number, y: number, dead: boolean, service: boolean)}
 {@const lights = dead ? "#718084" : service ? "#8ae6f6" : "#87f0b9"}
<g transform={'translate('+x+' '+y+')'}>
 <ellipse cx="74" cy="199" rx="100" ry="24" fill="#29493d" opacity=".26" filter="url(#blur)"/>
 <path d="M0 0 45-26 152-12 107 15Z" fill="url(#shell)" stroke="#a1b5b2"/>
 <path d="M108 14 152-12V173L108 201" fill="#829fa5" stroke="#607c83"/>
 <g transform="matrix(1 -.58 0 1 108 15)">
 <rect x="4" y="5" width="36" height="173" fill="#9eb6b9" stroke="#55727a"/>
 <rect x="9" y="13" width="25" height="76" rx="1" fill="url(#mesh)" opacity=".55"/>
 <rect x="9" y="100" width="25" height="67" rx="1" fill="url(#mesh)" opacity=".55"/>
 </g>
 <g transform="matrix(1 .14 0 1 0 0)">
 <rect y="180" x="4" height="11" width="100" fill="#304e56" rx="3"/>
 <rect width="108" height="186" rx="4" fill="url(#panel)" stroke="#78949b" stroke-width="1.5"/>
 <rect x="7" y="6" width="94" height="172" rx="3" fill="url(#inner)" stroke="#f4f6f2" stroke-width="1.6"/>
 <rect x="12" y="11" width="83" height="13" rx="2" fill={dead?"#7e8c90":service?"#398eac":"#27766f"}/>
 {#each Array(12) as _,i}<rect x={15+i*6.4} y="15" width="4" height="5" rx=".6" fill="#20343d" stroke="#e2eae3" stroke-width=".6"/>{/each}
 {#each Array(8) as _,j}<g transform={'translate(12 '+(30+j*18)+')'}>
 <rect width="83" height="16" rx="1" fill={j%2?"#728891":"#90a3a7"}/>
 <rect x="4" y="2" width="55" height="12" fill={service?"#365565":"url(#mesh)"}/>
 {#if service}{#each Array(6) as _,i}<rect x={6+9*i} y="3" width="6.5" height="10" rx=".7" fill="#648590" stroke="#adc5c8" stroke-width=".5"/>{/each}{/if}
 <rect x="63" y="3" width="15" height="10" rx="2" fill="#2c4752"/>
 <circle cx="67" cy="8" r="2" fill={lights}/><circle cx="73" cy="8" r="1.5" fill={dead?"#718084":j%3?"#ffcf85":lights}/>
 </g>{/each}
 {#if !dead}<rect x="76" y="32" width="14" height="136" fill={lights} opacity=".24" filter="url(#glow)"/>{/if}
 {#each [0,1,2] as j}<path d={'M'+(18+j*7)+' 19q-24 '+(3+j*3)+' -14 '+(27+j*9)+'T15 '+(54+j*13)} stroke={dead?"#889ca6":["#f9ac4b","#60c0cd","#6db5ae"][j]} fill="none" stroke-width="2.5" stroke-linecap="round"/>{/each}
 </g></g>
{/snippet}

{#snippet desk(x:number, y:number, checking:boolean)}
<g transform={'translate('+x+' '+y+')'}>
 <ellipse cx="87" cy="94" rx="112" ry="35" fill="#183934" opacity=".23" filter="url(#blur)"/>
 {#each [[6,30],[61,0],[145,53],[200,22]] as [x,y]}<rect x={x} y={y} width="9" height="65" rx="2" fill="#9c7956"/>{/each}
 <path d="M0 27 61-6 215 17 153 55 0 34Z" fill="#ac7c4a"/><path d="M0 27 61-8 215 14 153 49Z" fill="url(#wood)" stroke="#b58b59" stroke-width="1.3"/>
 {#each [0,1] as i}
 {@const ink = checking ? "#9a713c" : i ? rust : teal} <g transform={i?"matrix(.79 .126 0 .79 114 -42)":"matrix(.79 .126 0 .79 32 -55)"}>
 <ellipse cx="42" cy="70" rx="26" ry="6" fill="#775837" opacity=".3"/>
 <path d="M24 67H58L65 71H16Z" fill="#49606a"/><path d="M34 51H51V69H34Z" fill="#6f878e"/>
 <rect x="-4" y="-4" width="96" height="63" rx="5" fill="#354d56" stroke="#143137"/>
 <rect width="88" height="54" rx="2" fill="url(#screen)"/>
 <path d="M0 3H88" stroke={ink} stroke-width="6"/>
 <text x="10" y="43" fill="#1d4547" font-size="36" font-weight="700">{i?"B":"A"}</text>
 <circle cx="63" cy="30" r="17" fill={ink}/>
 {#if checking}<path d="M56 30H70" stroke="white" stroke-width="5" stroke-linecap="round"/>{:else}
 <path d={i?"M57 24L69 36 M69 24L57 36":"M54 30L61 37L72 23"} stroke="white" stroke-width="4.5" stroke-linejoin="round" fill="none" stroke-linecap="round"/>{/if}
 </g>{/each}
 <path d="M55 14 120 24 102 34 39 25Z" fill="#f4f1e6" stroke="#7a817d"/>
 <path d="M56 17 112 25 M49 21 105 29" stroke="#7e8b87" stroke-width="2" stroke-dasharray="3 2"/>
 <ellipse cx="137" cy="32" rx="10" ry="5.5" fill="#eef1e8" stroke="#919d96"/>
 <g transform="translate(7 66)">
 <path d="M18 48 79 40M54 30 39 53M48 44V8" stroke="#496471" stroke-width="7" stroke-linecap="round"/>
 <path d="M6 7Q28-13 64-10T80 18Q59 34 29 24Z" fill="#c77e42"/>
 <path d="M4 0Q28-19 64-16T80 10Q59 26 27 19Z" fill="url(#seat)" />
 <path d="M1 5Q-13-34 1-43Q12-52 44-43Q69-35 65-21L59 11Q57 21 30 18Q5 17 1 5Z" fill="#bf7237"/>
 <path d="M-1 2Q-15-37-1-46Q12-55 44-46Q60-42 62-32L57 5Q56 15 30 12Q4 11-1 2Z" fill="url(#seat)"/>
 </g></g>
{/snippet}

{#snippet note(x:number,y:number,w:number,word:string,color:string,stem:number,small:boolean)}
 {@const h = small ? 31 : 35}
<g transform={'translate('+x+' '+y+')'}>
 <path d={'M0 '+h+'v'+stem} stroke={color} stroke-width="1.8" stroke-dasharray="3 3"/><circle cy={h+stem} r="4" fill={color} stroke="#fff" stroke-width="1.6"/>
 <rect x={-w/2} width={w} height={h} rx={h/2} fill="#fffef8" stroke={color} stroke-opacity=".19"/>
 <text text-anchor="middle" y={small?22:24} font-size={small?18:20} font-weight="650" fill={color}>{word}</text>
 </g>
{/snippet}

{#snippet cable(d:string,active:boolean,muted:boolean)}
<g fill="none" stroke-linecap="round" stroke-linejoin="round" class="wire">
 <path d={d} stroke="#fffdf4" stroke-width="12"/>
 <path d={d} stroke={active?teal:muted?"#abb8b5":"#7b918b"} stroke-width={active?7:3} stroke-dasharray={active?undefined:"7 8"}/>
 </g>
{/snippet}

<svg class="art" role="img" aria-label={cut?"甲断电后，虚拟机 A 的测试请求改由乙转发。":"虚拟机 A 的测试请求经过甲，到达报送系统入口。乙也能转发。"} viewBox={mobile?"0 0 520 352":"0 0 960 550"}>
 <defs>
 {#each [
 ["shell","#fffcf5","#cfdedc"],["tile","#f7f7ef","#dae7de"],["panel","#e0ecec","#a4b8ba"],["wood","#f6cd90","#cf935b"],["blue","#72c3d2","#4b98ac"],["screen","#f3fcfd","#d4e8ef"],["seat","#eeb85a","#c27639"],["pot","#e59964","#b9593c"],["leaf","#609f6b","#226358"],["glass","#f3f8ef","#c8e6e3"],["inner","#4b6471","#263e4b"]
 ] as [id,a,b]}<linearGradient id={id} x1="0" x2=".5" y1="0" y2="1"><stop stop-color={a}/><stop offset="1" stop-color={b}/></linearGradient>{/each}
 <pattern id="floor" x="0" y="0" width="91" height="48" patternUnits="userSpaceOnUse"><path d="M0 24 45.5 0 91 24 45.5 48Z" fill="none" stroke="#99b7ad" stroke-width="1" opacity=".4"/></pattern>
 <pattern id="mesh" width="5" height="4" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".85" fill="#173842"/><circle cx="4" cy="3" r=".75" fill="#183542"/></pattern>
 <filter id="blur" x="-50%" y="-100%" width="200%" height="300%"><feGaussianBlur stdDeviation="6"/></filter>
 <filter id="glow" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="3.5"/></filter>
 <linearGradient id="sky" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#9ac9da"/><stop offset="1" stop-color="#fff3ca"/></linearGradient>
 <clipPath id="roomFloor"><path d="M26 274 351 124 937 237 623 520 181 476Z"/></clipPath>
 </defs>
 <g transform={mobile?"translate(1 23) scale(.54 .59)":undefined}><g>
 <ellipse cx="480" cy="411" rx="385" ry="86" fill="#1b5a44" filter="url(#blur)" opacity=".12"/>
 <path d="M26 274 351 124 937 237 623 520 181 476 26 274Z" fill="url(#tile)"/>
 <path d="M26 274 181 476 623 520 937 237V249L623 533 181 488 26 286Z" fill="#bbcfc7"/>
 <path d="M181 476 623 520V533L181 488" fill="#f9f8ed"/>
 <g clip-path="url(#roomFloor)"><rect width="960" height="550" fill="url(#floor)"/><path d="M157 213 346 125 655 442 448 462Z" fill="#fff8d9" opacity=".4"/></g>
 <path d="M26 274V159L351 22V124Z" fill="#ddeae6"/>
 <path d="M351 22 937 118V237L351 124Z" fill="#cfdfd9"/>
 <path d="M26 164 351 26 937 123" fill="none" stroke="#fafff8" stroke-width="9" stroke-linejoin="round"/>
 <path d="M26 266 351 117 937 231" stroke="#96aba7" stroke-width="5" fill="none"/>
 <g transform="matrix(1 -.426 0 1 69 163)">
 <rect width="242" height="77" fill="url(#sky)" stroke="#83a6a8" stroke-width="5"/>
 <circle cx="54" cy="29" r="15" fill="#fff1ad"/>
 <path d="M0 57 59 37 89 45 156 18 184 35 224 27 242 40V78H0Z" fill="#95bbb1"/><path d="M0 65 53 52 123 62 186 45 242 51V78H0Z" fill="#64998d"/>
 {#each Array(20) as _,i}<path d="M-8 0 0-29 8 0Z" transform={'translate('+(9+11.8*i)+' 75) scale('+(.55+.6*Math.abs(Math.sin(i*124)))+')'} fill={i%2?"#497e72":"#3f7366"}/>{/each}
 <path d="M0 0H242V78H0ZM80 0V77M161 0V77" fill="none" stroke="#fef9eb" stroke-width="6"/><path d="M-5 80H247" stroke="#cfa26b" stroke-width="6"/>
 </g>
 <g transform="matrix(1 .165 0 1 366 45)">
 {#each Array(10) as _,i}<path d={'M'+(i*57+7)+' 0v74'} stroke="#b7ceca" stroke-width="1.5"/>{/each}
 <rect x="23" y="12" width="504" height="13" fill="#92b3b3"/><rect x="23" y="12" width="504" height="6" fill="#edf3ec"/>
 <path d="M72 25v51M87 25v51M266 25v51M278 25v51M463 25v51" stroke="#a2bdb8" stroke-width="4"/>
 </g>
 {@render plant(81,286,.92)}{@render plant(887,246,.8)}
 </g></g>
 {@render cable(cut?a:b, false, cut)}
 {@render cable(cut?b:a, true, false)}
 <g transform={mobile?"translate(4 42) scale(.52 .56)":undefined}>
 {@render desk(mobile?35:104,mobile?342:318,phase===1)}
 {@render rack(mobile?322:349,mobile?111:112,cut,false)}
 {@render rack(mobile?510:534,mobile?171:152,false,false)}
 {@render rack(mobile?731:732,mobile?213:205,false,true)}
 </g>
 {#if !compact}<g>
 {#if mobile}<g>
 {@render note(70,122,103,"测试端","#25483f",42,true)}
 {@render note(213,22,cut?133:100,cut?"甲已断电":"设备甲",cut?rust:teal,39,true)}
 {@render note(305,79,103,"设备乙",cut?teal:"#62766f",16,true)}
 {@render note(434,108,111,"报送入口","#25483f",22,true)}
 </g>{:else}<g>
 {@render note(171,169,146,"两台虚拟机","#25483f",47,false)}
 {@render note(433,22,cut?145:120,cut?"甲已断电":"设备甲",cut?rust:teal,33,false)}
 {@render note(620,66,121,"设备乙",cut?teal:"#62766f",31,false)}
 {@render note(819,110,128,"报送入口","#25483f",40,false)}
 </g>{/if}
 </g>{/if}
 {#if cut}<g transform={'translate('+pin[0]+' '+pin[1]+')'}>
 <circle class="alarm" r="15" stroke={rust} stroke-width="3" fill="none"/>
 <circle r={mobile?13:17} fill={rust} stroke="#fffcf4" stroke-width="3"/>
 <path d="M-5-5 5 5M5-5-5 5" stroke="#fff" stroke-width="3.6" stroke-linecap="round"/>
 </g>{/if}
 {#if !compact}<g opacity="0"><circle r="10.5" fill="#ffbe55" stroke="#fffaf0" stroke-width="3"/><circle r="3.25" fill="#a95e16"/><animateMotion bind:this={pulse} dur="1.65s" begin="indefinite" keyPoints={verify?"1;0":"0;1"} keyTimes="0;1" calcMode="linear" path={cut?b:a}/></g>{/if}
 <g transform={mobile?"translate(138 320)":"translate(246 482)"}>
 <path d="M0 0H39" stroke={teal} stroke-width="6" stroke-linecap="round"/>
 <text x="50" y="6" fill="#275951" font-size={mobile?17:18} font-weight="600">{verify?"A 仍能收到回复":cut?"乙接手转发":"甲负责转发"}</text>
 {#if !verify}<g transform={mobile?"translate(160 0)":"translate(184 0)"}><path d="M0 0H39" stroke="#879d97" stroke-width="3" stroke-dasharray="7 5"/><text x="50" y="6" fill="#425e59" font-size={mobile?17:18}>{cut?"中断":"另一路"}</text></g>{/if}
 </g>
 </svg>
