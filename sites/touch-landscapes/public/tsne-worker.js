self.window=self;
importScripts('/vendor/tsne.js');
onmessage=e=>{try{const {items,perplexity}=e.data;if(items.length<3){postMessage({points:items.map((d,i)=>({id:d.id,x:i,y:0}))});return}const tsne=new tsnejs.tSNE({dim:2,perplexity:Math.min(perplexity,Math.max(1,(items.length-1)/3)),epsilon:10});tsne.initDataRaw(items.map(d=>d.descriptor));for(let i=0;i<600;i++){tsne.step();if(i%100===0)postMessage({progress:i/600})}postMessage({points:tsne.getSolution().map((p,i)=>({id:items[i].id,x:p[0],y:p[1]}))})}catch(error){postMessage({error:error.message})}};
