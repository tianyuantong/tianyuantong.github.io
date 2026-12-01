import { visit } from "unist-util-visit";

function escapeHtml(text) {
	return text
		.replaceAll("&", "&amp;")
		.replaceAll("<", "&lt;")
		.replaceAll(">", "&gt;")
		.replaceAll('"', "&quot;");
}

export function remarkMermaid() {
	return (tree) => {
		visit(tree, "code", (node, index, parent) => {
			if (node.lang !== "mermaid" || index === undefined || !parent) {
				return;
			}
			const encoded = encodeURIComponent(node.value.trim());
			parent.children[index] = {
				type: "html",
				value: `<div class="mermaid-wrapper my-6 flex justify-center overflow-x-auto rounded-xl border border-black/5 bg-black/[0.02] p-4 dark:border-white/10 dark:bg-white/[0.03]" data-mermaid="${encoded}"><pre class="mermaid m-0 bg-transparent p-0 text-xs opacity-70">${escapeHtml(node.value.trim())}</pre></div>`,
			};
		});
	};
}
