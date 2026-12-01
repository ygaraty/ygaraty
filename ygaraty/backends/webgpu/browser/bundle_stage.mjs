// Transfer only the assigned, hash-verified tensor pieces to the resident helper.
import {StagePipe} from './stage_pipe.mjs';
export function supportsSpecialized({manifest, fixture}) {
  const config = manifest.config;
  if (manifest.plan?.family !== "qwen35" || config?.hidden !== 1024 ||
      config.intermediate !== 3584 || config.layers !== 24 || !config.tied_embeddings ||
      config.linear_k_heads !== 16 || config.linear_v_heads !== 16 ||
      config.attention_heads !== 8 || config.attention_kv_heads !== 2) return false;
  if (fixture.max_positions > 4096 || fixture.kv !== "f16" ||
      (fixture.conversations || 1) !== 1 || fixture.draft || fixture.digests) return false;
  if (manifest.head && manifest.head.vocab !== 248320) return false;
  const embedding = manifest.embed?.chunks || [];
  if (manifest.embed && embedding.reduce((n, t) => n + t.shape[0], 0) !== 248320) return false;
  const weights = manifest.layers.flatMap(layer => Object.values(layer.tensors));
  return weights.concat(embedding, manifest.head?.chunks || [])
    .every(t => t.kind === "BF16" || t.kind === "F32");
}

export class BundleStage extends StagePipe {
  constructor([helper,python], a, budget) {
    super();
    this.configure(a, budget);
    this.child=new Deno.Command(helper,{args:[python],stdin:'piped',stdout:'piped',stderr:'inherit'}).spawn();
    this.reader=this.child.stdout.getReader(); this.writer=this.child.stdin.getWriter(); this.pending=new Uint8Array();
  }
  configure(a, budget) {
    const [first,end]=a.assignment.layers, f=a.fixture, context=f.max_positions;
    if (![first,end,context].every(Number.isSafeInteger) || first<0 || first>=end || end>24 ||
        context<2 || context>4096 || (f.conversations||1)!==1 || f.draft || f.digests || f.kv!=='f16' ||
        a.manifest.plan?.family!=='qwen35' || (first===0)!==!!a.manifest.embed || (end===24)!==!!a.manifest.head)
      throw Error('Unsupported native Qwen assignment');
    const pieces=Object.entries(a.hashes).map(([name,hash])=>[name,hash,a.file_bytes[name]]);
    const unique=new Map(pieces.map(([,hash,size])=>[hash,size]));
    if (budget && [...unique.values()].reduce((a,b)=>a+b,0)>budget)
      throw Error('Assigned weights exceed contributor memory budget');
    this.descriptor={report_backend:true,first,end,context,manifest:a.manifest,pieces};
    this.plan=a.manifest.plan; this.positions=[0]; this.hidden=1024;
    this.output=end===24; this.first=first===0; this.capacity=context;
  }
  async reassign(a, budget) {
    this.configure(a, budget);
    await this.writer.write(Uint8Array.of(65));  // release the old assignment before streaming its replacement
  }
  async load(fetchOne) {
    try {
      const bytes=new TextEncoder().encode(JSON.stringify(this.descriptor));
      const header=new DataView(new ArrayBuffer(4)); header.setUint32(0,bytes.length,true);
      await this.writer.write(new Uint8Array(header.buffer)); await this.writer.write(bytes);
      const sent=new Set();
      for(const [name,hash] of this.descriptor.pieces) {
        if(sent.has(hash)) continue;
        const data=await fetchOne(name); await this.writer.write(new Uint8Array(data));
        sent.add(hash);
      }
      await super.load();
    } catch(error) {await this.close(); throw error;}
  }
}
