import {env} from 'cloudflare:workers';
import {getChatGPTUser} from '../../chatgpt-auth';
export const dynamic='force-dynamic';
export async function GET(){const u=await getChatGPTUser();if(!u)return new Response('Sign in required',{status:401});const row=await env.DB!.prepare('SELECT data FROM layouts WHERE owner=?').bind(u.userId).first<{data:string}>();return Response.json(row?JSON.parse(row.data):null,{headers:{'Cache-Control':'no-store'}})}
export async function POST(request:Request){
 const u=await getChatGPTUser();if(!u)return new Response('Sign in required',{status:401});
 const origin=request.headers.get('origin');if(origin&&origin!==new URL(request.url).origin)return new Response('Forbidden',{status:403});
 if(Number(request.headers.get('content-length'))>150000)return new Response('Too large',{status:413});
 const d:any=await request.json();if(!Array.isArray(d.points)||d.points.length>500||!d.points.every((p:any)=>typeof p.id==='string'&&p.id.length<=100&&Number.isFinite(p.x)&&Number.isFinite(p.y)))return new Response('Invalid layout',{status:400});
 if(d.grid&&(!Array.isArray(d.grid)||d.grid.length!==d.points.length||!d.grid.every((p:any)=>typeof p.id==='string'&&p.id.length<=100&&Number.isFinite(p.x)&&Number.isFinite(p.y))))return new Response('Invalid grid',{status:400});
 await env.DB!.prepare('INSERT INTO layouts(owner,updated,data) VALUES(?,?,?) ON CONFLICT(owner) DO UPDATE SET updated=excluded.updated,data=excluded.data').bind(u.userId,new Date().toISOString(),JSON.stringify({points:d.points,grid:d.grid||null,method:['browser-exact-assignment','shufflesnap-0.4.0'].includes(d.method)?d.method:null,perplexity:d.perplexity,featureVersion:'spatial-gradient-v1'})).run();return Response.json({saved:true});
}
