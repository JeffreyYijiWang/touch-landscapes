import { env } from 'cloudflare:workers';
import { getChatGPTUser } from '../../chatgpt-auth';
import { validateMetadata,imageMime } from '../../../lib/atlas-validation';
export const dynamic='force-dynamic';
const fail=(message:string,status=400)=>Response.json({error:message},{status});
export async function GET(){
 const user=await getChatGPTUser();if(!user)return fail('Sign in to use your private library.',401);
 if(!env.DB)return fail('Database is not configured.',503);
 const {results}=await env.DB.prepare('SELECT id,label,category,created,width,height,descriptor,feature_version FROM captures WHERE owner=? ORDER BY created DESC LIMIT 500').bind(user.userId).all();
 return Response.json({items:results.map((r:any)=>({...r,descriptor:JSON.parse(r.descriptor),image:`/api/captures/${r.id}/image`,original:`/api/captures/${r.id}/image?original=1`}))},{headers:{'Cache-Control':'private, no-store'}});
}
export async function POST(request:Request){
 const user=await getChatGPTUser();if(!user)return fail('Sign in to save captures.',401);
 const origin=request.headers.get('origin');if(origin&&origin!==new URL(request.url).origin)return fail('Cross-origin writes are not allowed.',403);
 if(!env.DB||!env.BUCKET)return fail('Storage is not configured.',503);
 if(Number(request.headers.get('content-length'))>22*1024*1024)return fail('Maximum request size is 22 MB.',413);
 try{
  const form=await request.formData(),original=form.get('original'),preview=form.get('preview');
  if(!(original instanceof File)||!(preview instanceof File))return fail('Original image and preview are required.');
  if(original.size>20*1024*1024||preview.size>1024*1024)return fail('Original limit: 20 MB. Preview limit: 1 MB.',413);
  const meta=validateMetadata(JSON.parse(String(form.get('metadata'))));
  const count=await env.DB.prepare('SELECT COUNT(*) AS n FROM captures WHERE owner=?').bind(user.userId).first<{n:number}>();
  if(count&&count.n>=500)return fail('This atlas supports 500 captures. Export the collection before starting another.',409);
  const bytes=new Uint8Array(await original.arrayBuffer()),small=new Uint8Array(await preview.arrayBuffer()),mime=imageMime(bytes),pmime=imageMime(small);
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(v=>v.toString(16).padStart(2,'0')).join('');
  const ownerHash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(user.userId)))).slice(0,16).map(v=>v.toString(16).padStart(2,'0')).join('');
  const id=ownerHash+'-'+digest,exists=await env.DB.prepare('SELECT id FROM captures WHERE id=? AND owner=?').bind(id,user.userId).first();
  if(exists)return Response.json({id,duplicate:true});
  const originalKey=`captures/${id}/original`,previewKey=`captures/${id}/preview`;
  await env.BUCKET.put(originalKey,bytes,{httpMetadata:{contentType:mime}});
  await env.BUCKET.put(previewKey,small,{httpMetadata:{contentType:pmime}});
  try{await env.DB.prepare('INSERT INTO captures (id,owner,label,category,created,width,height,descriptor,feature_version,original_key,preview_key,mime) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)').bind(id,user.userId,meta.label,meta.category,new Date().toISOString(),meta.width,meta.height,JSON.stringify(meta.descriptor),meta.featureVersion,originalKey,previewKey,mime).run();}
  catch(error){await env.BUCKET.delete([originalKey,previewKey]);throw error;}
  return Response.json({id,duplicate:false},{status:201});
 }catch(error){return fail(error instanceof SyntaxError?'Invalid metadata.':error instanceof Error?error.message:'Upload failed.');}
}
