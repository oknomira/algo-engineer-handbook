#!/usr/bin/env node
/**
 * Render LaTeX math to HTML using KaTeX.
 *
 * Usage: echo '\text{Attention}(Q,K,V)' | node scripts/render-math.js
 *        echo 'x^2 + y^2' | node scripts/render-math.js --display
 *
 * Input:  LaTeX formula on stdin
 * Output: HTML span on stdout (class="katex" / class="katex-display")
 *
 * Exit codes: 0 = success, 1 = KaTeX error (stderr has error message)
 */

const katex = require('katex');
const displayMode = process.argv.includes('--display');

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => input += chunk);
process.stdin.on('end', () => {
    input = input.trim();
    if (!input) {
        process.stdout.write('');
        process.exit(0);
    }
    try {
        const html = katex.renderToString(input, {
            displayMode: displayMode,
            throwOnError: true,
            strict: false,
            trust: true,
        });
        process.stdout.write(html);
        process.exit(0);
    } catch (e) {
        process.stderr.write(e.message);
        process.exit(1);
    }
});
