<script lang="ts">
	import type { SearchResult } from "@/global";

	let dialog: HTMLDialogElement;
	let keyword = "";
	let message = "";
	let matches: SearchResult[] = [];
	let index: Promise<Window["pagefind"]> | undefined;
	let request = 0;
	async function search(query: string) {
		const current = ++request;
		matches = [];
		message = "";
		if (!query) return;
		message = "正在查找…";
		try {
			const path = "/pagefind/pagefind.js";
			index ??= import(/* @vite-ignore */ path);
			const engine = await index;
			const found = await engine.search(query);
			const items = await Promise.all(found.results.map(item => item.data()));
			if (current !== request) return;
			matches = items;
			message = items.length ? "" : "没找到，换个短一点的词试试。";
		} catch {
			index = undefined;
			if (current === request) message = "暂时没能加载索引，可以先去归档里找。";
		}
	}

	function shortcut(event: KeyboardEvent) {
		if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
			event.preventDefault();
			dialog.showModal();
		}
	}
</script>

<svelte:window on:keydown={shortcut} />
<button class="find" aria-label="搜索" title="搜索（⌘ K / Ctrl K）" on:click={() => dialog.showModal()}>
	<svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
		<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6" stroke-linecap="round"/>
	</svg>
</button>
<dialog bind:this={dialog} aria-label="搜索文章和图解">
	<form method="dialog" class="find-box">
		<input type="search" aria-label="关键词" placeholder="搜文章和图解" value={keyword}
			on:input={e => { keyword = e.currentTarget.value; search(keyword.trim()); }}
			on:keydown={e => { if (e.key === "Enter") e.preventDefault(); }}/>
		<button>关闭</button>
	</form>
	<div class="find-list">
		<p role="status">{message}</p>
		{#each matches as match}
			<a href={match.url}><b>{match.meta.title}</b><div>{@html match.excerpt}</div></a>
		{/each}
		{#if !matches.length}
			<a href="/archive/">去归档看看 →</a>
		{/if}
	</div>
</dialog>
