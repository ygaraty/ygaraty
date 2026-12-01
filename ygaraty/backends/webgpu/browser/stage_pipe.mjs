export class StagePipe {
  async read(n) {
    const out=new Uint8Array(n);
    for(let i=0;i<n;){
      if(!this.pending.length){
        const {value,done}=await this.reader.read();
        if(done) throw Error('Native stage exited');
        this.pending=value;
      }
      const take=Math.min(n-i,this.pending.length);
      out.set(this.pending.subarray(0,take),i); i+=take;
      this.pending=this.pending.subarray(take);
    }
    return out;
  }
  async load(){
    const expected='ready 1024 24\n';
    const greeting=new TextDecoder().decode(await this.read(expected.length));
    const typed=greeting==='typed 1024 24\n';
    this.batchPrefill=typed || greeting==='batch 1024 24\n';
    this.backend=undefined;
    if(typed) {
      const [length]=await this.read(1);
      this.backend=new TextDecoder().decode(await this.read(length));
    }
    if(!this.batchPrefill && greeting!==expected)
      throw Error('Native stage initialization failed');
  }
  async reset(){
    await this.writer.write(Uint8Array.of(82));
    if((await this.read(1))[0]!==82) throw Error('Native reset failed');
    this.positions[0]=0;
  }
  async run({ids,hidden,tokens,slot},emit){
    if(slot!==0 || !Number.isSafeInteger(tokens) || tokens<1 || tokens+this.positions[0]>this.capacity ||
       (this.first ? ids?.length!==tokens : hidden?.length!==tokens*1024))
      throw Error('Invalid native stage input or exhausted context');
    this.hiddenOutput=this.output?null:new Float32Array(tokens*1024);
    for(let i=0;i<tokens;){
      const count=this.batchPrefill ? Math.min(64,tokens-i) : 1;
      const batch=count>1;
      const data=this.first ? Int32Array.from(ids.slice(i,i+count)) : hidden.subarray(i*1024,(i+count)*1024);
      const last=this.output && emit && i+count===tokens;
      const header=batch?5:1;
      const request=new Uint8Array(header+data.byteLength);
      request[0]=batch ? (last?69:80) : (last?76:70);  // E/P (chunk) or L/F (one token)
      if(batch) new DataView(request.buffer).setUint32(1,count,true);
      request.set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength),header);
      await this.writer.write(request);
      const reply=await this.read(this.output?(last?4:1):count*4096);
      if(last) this.token=new DataView(reply.buffer).getInt32(0,true);
      else if(!this.output) this.hiddenOutput.set(new Float32Array(reply.buffer),i*1024);
      i+=count;
    }
    this.positions[0]+=tokens;
  }
  next(){return this.token;}
  async close(){await this.writer.close().catch(()=>{}); await this.child.status;}
}
