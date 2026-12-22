const fs=require("fs"),assert=require("assert")
let nodes={}
const document={getElementById:id=>nodes[id]??={}}
const set=(m,b,c)=>{nodes.market={value:m};nodes.budget={value:b};nodes.cost={value:c}}
set('Harbor',60000,12)
eval(fs.readFileSync("curves.js","utf8")+fs.readFileSync("index.html","utf8").split('<script>')[1].split('</script>')[0]+
`console.log(nodes.insight.textContent)
for(let m of Object.keys(curves))for(let b of [6000,60000,120000])for(let c of [6,12,30]){
set(m,b,c);render();assert(!JSON.stringify(nodes).includes('NaN'));assert(nodes.rows.innerHTML.split('<tr>').length===4);assert(nodes.chart.innerHTML.includes('polyline'))
}`)
