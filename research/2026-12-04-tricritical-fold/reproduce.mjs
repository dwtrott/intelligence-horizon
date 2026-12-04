import {readFileSync, writeFileSync} from 'node:fs';
import {run, plot} from './run.mjs';
const input=JSON.parse(readFileSync(new URL('../2026-12-04-sequential-personalization/input.json',import.meta.url),'utf8'));
const result=run(input);
writeFileSync(new URL('./results.json',import.meta.url),JSON.stringify(result,null,2)+'\n');
writeFileSync(new URL('./results.svg',import.meta.url),plot(result));
