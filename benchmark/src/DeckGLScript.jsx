import React, { useState, useEffect, useRef } from 'react';
import DeckGL from '@deck.gl/react';
import { LineLayer, ScatterplotLayer } from '@deck.gl/layers';
import { OrthographicView } from '@deck.gl/core';
import Papa from 'papaparse';

const categoryColors = {
    'yellow': [252, 211, 77],
    'black': [107, 114, 128],
    'green': [52, 211, 153],
    'red': [248, 113, 113]
};
const DeckGLBenchmark = ({edgeLimit = 49000 }) => {
  const [graphData, setGraphData] = useState({ nodes: [], edges: [] });
  const [loading, setLoading] = useState(true);
  const [benchmarks, setBenchmarks] = useState({});
  
  const timingsRef = useRef({});
  const hasLoadedRef = useRef(false);
  const wsRef = useRef(null);

  useEffect(() => {
      console.log('Connecting to WebSocket...');
      
      const ws = new WebSocket('ws://localhost:8765/ws');
      wsRef.current = ws;
      let receivedMetadata = false;
      let layoutBuffer = null;
      let edgesBuffer = null;
      
      ws.binaryType = 'arraybuffer';
      
      ws.onopen = () => {
        console.log('WebSocket connected');
      };
      
      ws.onmessage = async (event) => {
        if (typeof event.data === 'string') {
          const metadata = JSON.parse(event.data);
          console.log('Received metadata:', metadata);
          receivedMetadata = true;
          timingsRef.current.backend_layout_time = metadata.backend_layout_time;
        } else {
          if (!layoutBuffer) {
            layoutBuffer = event.data;
            console.log('Received layout buffer:', layoutBuffer.byteLength, 'bytes');
          } else if (!edgesBuffer) {
            edgesBuffer = event.data;
            console.log('Received edges buffer:', edgesBuffer.byteLength, 'bytes');
            
            processArrowData(layoutBuffer, edgesBuffer);
          }
        }
      };
      
      ws.onerror = (error) => {
        console.error('WebSocket error:', error);
      };
      
      ws.onclose = () => {
        console.log('WebSocket closed');
      };
      
      return () => {
        ws.close();
      };
    }, []);
    
    const processArrowData = (layoutBuffer, edgesBuffer) => {
      console.log('Processing Arrow data...');
      
      // Benchmark 1: Parse Arrow buffers
      const startParse = Date.now();
      const layoutTable = window.Arrow.tableFromIPC(new Uint8Array(layoutBuffer));
      const edgesTable = window.Arrow.tableFromIPC(new Uint8Array(edgesBuffer));
      timingsRef.current.arrow_parsing = Date.now() - startParse;
      console.log(`Arrow Parsing: ${timingsRef.current.arrow_parsing}ms`);
      
      // Benchmark 2: Convert to JS objects
      const startConversion = Date.now();

      const nodeMap = new Map();
      const neededNodeIds = new Set();

      // Check which columns exist
      const hasCategory = edgesTable.schema.fields.some(f => f.name === 'category');
      const hasInfluence = edgesTable.schema.fields.some(f => f.name === 'influence');
      const hasDerivative = edgesTable.schema.fields.some(f => f.name === 'derivative');

      const edgeLimit = 49000;
      const edgesList = [];
      for (let i = 0; i < Math.min(edgesTable.numRows, edgeLimit); i++) {
          const sourceId = String(edgesTable.getChild('source_id').get(i));
          const targetId = String(edgesTable.getChild('target_id').get(i));
          
          edgesList.push({
              source: sourceId,
              target: targetId,
              influence: hasInfluence ? edgesTable.getChild('influence').get(i) : 1,
              derivative: hasDerivative ? edgesTable.getChild('derivative').get(i) : 0,
              category: hasCategory ? edgesTable.getChild('category').get(i) : 'black'
          });
          
          neededNodeIds.add(sourceId);
          neededNodeIds.add(targetId);
      }

      for (let i = 0; i < layoutTable.numRows; i++) {
          const nodeId = String(layoutTable.getChild('node_id').get(i));
          
          if (neededNodeIds.has(nodeId)) {
              const nodeMass = layoutTable.getChild('mass')?.get(i) || 17;
              const nodeSize = Math.max(5, nodeMass / 2);
              
              nodeMap.set(nodeId, {
                  id: nodeId,
                  label: `node_${nodeId}`,
                  mass: nodeMass,
                  size: nodeSize,
                  tagged: layoutTable.getChild('tagged')?.get(i),
                  reactive: layoutTable.getChild('reactive')?.get(i),
                  max_speed: layoutTable.getChild('max_speed')?.get(i),
                  x: layoutTable.getChild('x').get(i),
                  y: layoutTable.getChild('y').get(i)
              });
          }
      }
      
      const nodes = Array.from(nodeMap.values());
      timingsRef.current.data_conversion = Date.now() - startConversion;
      console.log(`Data Conversion: ${timingsRef.current.data_conversion}ms`);
      
      // Benchmark 3: Edge Preparation
      const startEdgePrep = Date.now();
      
      const filteredEdges = edgesList.filter(edge => 
          nodeMap.has(edge.source) && nodeMap.has(edge.target)
      );
      
      const edges = filteredEdges.map((edge) => {
          const source = nodeMap.get(edge.source);
          const target = nodeMap.get(edge.target);
          const influence = edge.influence;
          const width = 1 + (Math.min(Math.abs(influence), 8) / 8) * 3;
          const opacity = 0.4 + (Math.min(Math.abs(influence), 8) / 8) * 0.5;

          return {
              sourcePos: [source.x, source.y, 0],
              targetPos: [target.x, target.y, 0],
              color: [...(categoryColors[edge.category] || [156, 163, 175]), opacity * 255],
              width
          };
      });
      
      timingsRef.current.edge_preparation = Date.now() - startEdgePrep;
      console.log(`Edge Preparation: ${timingsRef.current.edge_preparation}ms`);
      
      setGraphData({nodes, edges});
      setLoading(false);
      
      timingsRef.current.total_time = 
          timingsRef.current.backend_layout_time +
          timingsRef.current.arrow_parsing +
          timingsRef.current.data_conversion +
          timingsRef.current.edge_preparation;
      console.log(`Total Time: ${timingsRef.current.total_time}ms`);
      
      const benchmarkData = {
          ...timingsRef.current,
          node_count: nodes.length,
          edge_count: edges.length
      };
      
      setBenchmarks(benchmarkData);
      
      // Send timing data back to Python backend
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({
              type: 'frontend_timings',
              arrow_parsing: timingsRef.current.arrow_parsing,
              data_conversion: timingsRef.current.data_conversion,
              edge_preparation: timingsRef.current.edge_preparation,
              total_time: timingsRef.current.total_time,
              node_count: nodes.length,
              edge_count: edges.length
          }));
          console.log('Sent timing data to backend');
      }
  };

  const layers = [ 
    new LineLayer({
      id: 'edges',
      data: graphData.edges,
      getSourcePosition: d => d.sourcePos,
      getTargetPosition: d => d.targetPos,
      getColor: d => d.color,
      getWidth: d => d.width,
      widthMinPixels: 1
    }),
    new ScatterplotLayer({
      id: 'nodes',
      data: graphData.nodes,
      getPosition: d => [d.x, d.y, 0],
      getRadius: d => d.size,
      getFillColor: d => d.tagged ? [59, 130, 246] : [148, 163, 184],
      radiusMinPixels: 2,
      radiusMaxPixels: 50
    })
  ];

  return (
    <div style={{ width: '100vw', height: '100vh', position: 'fixed', top: 0, left: 0 }}>
      {loading && (
        <div style={{ padding: '20px', color: 'white' }}>Waiting for Python signal...</div>
      )}
      <DeckGL 
        views={new OrthographicView()} 
        initialViewState={{target: [0, 0, 0], zoom: 0}} 
        controller={true} 
        layers={layers} 
        style={{background: '#1a1a2e'}}
      /> 
      {!loading && (
        <div style={{
          position: 'absolute',
          top: '10px',
          left: '10px',
          background: 'rgba(0,0,0,0.8)',
          color: 'white',
          padding: '15px',
          borderRadius: '8px',
          fontFamily: 'monospace',
          fontSize: '12px',
          maxWidth: '300px'
        }}>
          <h3 style={{ margin: '0 0 10px 0' }}>DeckGL Benchmarks</h3>
          <div>Nodes: {benchmarks.node_count}</div>
          <div>Edges: {benchmarks.edge_count}</div>
          <hr style={{ margin: '10px 0' }} />
          <div><strong>Backend:</strong></div>
          <div>cuGraph Layout: {benchmarks.backend_layout_time?.toFixed(2)}ms</div>
          <hr style={{ margin: '10px 0' }} />
          <div><strong>Frontend:</strong></div>
          <div>Arrow Parsing: {benchmarks.arrow_parsing}ms</div>
          <div>Data Conversion: {benchmarks.data_conversion}ms</div>
          <div>Edge Prep: {benchmarks.edge_preparation}ms</div>
          <hr style={{ margin: '10px 0' }} />
          <div><strong>Total (layout start->render): {benchmarks.total_time}ms</strong></div>
        </div>
      )}
    </div>
  );
}

export default DeckGLBenchmark;