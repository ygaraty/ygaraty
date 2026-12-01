// Deno hosts the existing contributor protocol; the local child owns Metal inference.
import {StagePipe} from "./stage_pipe.mjs";
export class KyseStage extends StagePipe {
  constructor(config, assignment, budget) {
    super();
    const [helper, model, tokenizer, modelHash, tokenizerHash, modelBytes] = config;
    const f = assignment.fixture, pins = f.native_kyse;
    if (pins?.['model.bin'] !== modelHash || pins?.['tokenizer.bin'] !== tokenizerHash)
      throw Error('Native beta requires a session prepared from the same Kyse model and tokenizer');
    const [first, end] = assignment.assignment.layers;
    const cap = f.max_positions;
    if (![first,end,cap].every(Number.isSafeInteger) || first < 0 || end > 24 || first >= end ||
        cap < 2 || cap > 4096 || (f.conversations || 1) !== 1 || f.draft || f.digests ||
        (f.kv && f.kv !== 'f16') || (first===0)!==!!assignment.manifest.embed ||
        (end===24)!==!!assignment.manifest.head)
      throw Error('Unsupported Qwen native beta assignment (one slot, f16 cache, context up to 4096)');
    // Each process maps the whole file and allocates the full Kyse arena.
    if (budget && Number(modelBytes) + 512*1024**2 > budget)
      throw Error('Native checkpoint and state exceed the contributor memory budget');
    this.plan=assignment.manifest.plan;
    this.positions=[0]; this.hidden=1024; this.output=end===24;
    this.first=first===0; this.capacity=cap;
    this.child=new Deno.Command(helper,{args:[model,tokenizer,'metal',String(first),String(end),String(cap)],
      env:{YGARATY_STAGE_BATCH_PROTOCOL:'1'},stdin:'piped',stdout:'piped',stderr:'inherit'}).spawn();
    this.reader=this.child.stdout.getReader();
    this.writer=this.child.stdin.getWriter();
    this.pending=new Uint8Array();
  }
}

export async function checkKyse(config){
  const assignment={assignment:{layers:[0,24]},fixture:{max_positions:2,
    native_kyse:{'model.bin':config[3],'tokenizer.bin':config[4]}},manifest:{embed:true,head:true}};
  const s=new KyseStage(config,assignment);
  try{
    await s.load();await s.run({ids:[0],tokens:1,slot:0},true);
    if(!(s.token>=0)) throw Error('Native probe returned an invalid token');
    return {runtime:'native',backend:'Kyse Metal',model:'Qwen3.5-0.8B',beta:true,token:s.token};
  }finally{await s.close();}
}
