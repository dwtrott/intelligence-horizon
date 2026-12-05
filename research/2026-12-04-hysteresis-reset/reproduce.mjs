import fs from 'node:fs';
import {run,plot} from './run.mjs';
import {runReset} from './hidden-reset.mjs';
const input=JSON.parse(fs.readFileSync(new URL('../2026-12-04-sequential-personalization/input.json',import.meta.url),'utf8'));
const r=run(input);
for (const [name,data] of [['results.json',JSON.stringify(r,null,2)+'\n'],['results.svg',plot(r)],['hidden-reset.json',JSON.stringify(runReset(),null,2)+'\n']]) {const url=new URL(name,import.meta.url); if (fs.readFileSync(url,'utf8')!==data) throw Error('mismatch: '+name); console.log('verified '+name);}
