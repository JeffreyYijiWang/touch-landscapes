import { env } from 'cloudflare:workers';
import { getChatGPTUser } from '../../../../chatgpt-auth';
export const dynamic='force-dynamic';
export async function GET(request:Request,{params}:{params:Promise<{id:string}>}){
 const user=await getChatGPTUser();if(!user)return new Response('Sign in required',{status:401});
 const {id}=await params;if(!/^[a-f0-9]{32}-[a-f0-9]{64}$/.test(id))return new Response('Not found',{status:404});
 const row=await env.DB!.prepare('SELECT original_key,preview_key FROM captures WHERE id=? AND owner=?').bind(id,user.userId).first<{original_key:string,preview_key:string}>();
 if(!row)return new Response('Not found',{status:404});
 const object=await env.BUCKET!.get(new URL(request.url).searchParams.has('original')?row.original_key:row.preview_key);
 if(!object)return new Response('Not found',{status:404});
 return new Response(object.body,{headers:{'Content-Type':object.httpMetadata?.contentType||'application/octet-stream','Cache-Control':'private, max-age=3600','X-Content-Type-Options':'nosniff'}});
}
