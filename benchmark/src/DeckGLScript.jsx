import React, { useState, useEffect, useRef } from 'react';
import DeckGL from '@deck.gl/react';
import { LineLayer, ScatterplotLayer } from '@deck.gl/layers';
import { OrthographicView } from '@deck.gl/core';

const categoryColors = {
    'yellow': [252, 211, 77],
    'black': [107, 114, 128],
    'green': [52, 211, 153],
    'red': [248, 113, 113]
};

const DeckGLBenchmark = () => {
  const [graphData, setGraphData] = useState({ nodes: [], edges: [] });
  const [loading, setLoading] = useState(true);
  const [currentPhase, setCurrentPhase] = useState(0);
  const [benchmarks, setBenchmarks] = useState({
    phase1: {},
    phase2: {}
  });
  const [primaryNodeIds, setPrimaryNodeIds] = useState(new Set()); // Track phase 1/2 nodes for color 
  const [phase1NodeIds, setPhase1NodeIds] = useState(new Set());
  
  const timingsRef = useRef({});
  const wsRef = useRef(null);
  const phaseRef = useRef(0);

  useEffect(() => {
      console.log('Connecting to WebSocket...');
      
      const ws = new WebSocket('ws://localhost:8765/ws');
      wsRef.current = ws;
      
      let currentMetadata = null;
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
          currentMetadata = metadata;
          timingsRef.current.backend_layout_time = metadata.backend_layout_time;
          timingsRef.current.current_phase = metadata.phase;
        } else {
          if (!layoutBuffer) {
            layoutBuffer = event.data;
            console.log('Received layout buffer:', layoutBuffer.byteLength, 'bytes');
          } else if (!edgesBuffer) {
            edgesBuffer = event.data;
            console.log('Received edges buffer:', edgesBuffer.byteLength, 'bytes');
            
            processArrowData(layoutBuffer, edgesBuffer, currentMetadata);
            layoutBuffer = null;
            edgesBuffer = null;
            currentMetadata = null;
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
    
    const processArrowData = (layoutBuffer, edgesBuffer, metadata) => {
      const phase = metadata.phase;
      console.log(`Processing Phase ${phase} Arrow data...`);
      
      // Benchmark 1: Parse Arrow buffers
      const startParse = Date.now();
      const layoutTable = window.Arrow.tableFromIPC(new Uint8Array(layoutBuffer));
      const edgesTable = window.Arrow.tableFromIPC(new Uint8Array(edgesBuffer));
      const arrowParsing = Date.now() - startParse;
      console.log(`Arrow Parsing (Phase ${phase}): ${arrowParsing}ms`);
      
      // Benchmark 2: Convert to JS objects
      const startConversion = Date.now();

      const nodeMap = new Map();
      const primaryNodes = new Set();

      // Check which columns exist
      const hasCategory = edgesTable.schema.fields.some(f => f.name === 'category');
      const hasInfluence = edgesTable.schema.fields.some(f => f.name === 'influence');
      const hasDerivative = edgesTable.schema.fields.some(f => f.name === 'derivative');
      const hasPrimary = layoutTable.schema.fields.some(f => f.name === 'is_primary');

      // Build node map
      for (let i = 0; i < layoutTable.numRows; i++) {
          const nodeId = String(layoutTable.getChild('node_id').get(i));
          const nodeMass = layoutTable.getChild('mass')?.get(i) || 17;
          const nodeSize = Math.max(5, nodeMass / 2);
          const isPrimary = hasPrimary ? layoutTable.getChild('is_primary').get(i) : true;
          
          nodeMap.set(nodeId, {
              id: nodeId,
              label: `node_${nodeId}`,
              mass: nodeMass,
              size: nodeSize,
              tagged: layoutTable.getChild('tagged')?.get(i),
              reactive: layoutTable.getChild('reactive')?.get(i),
              max_speed: layoutTable.getChild('max_speed')?.get(i),
              x: layoutTable.getChild('x').get(i),
              y: layoutTable.getChild('y').get(i),
              isPrimary: isPrimary,
              phase: phase 
          });
          
          if (isPrimary) {
              primaryNodes.add(nodeId);
          }
      }
      
      const nodes = Array.from(nodeMap.values());
      const dataConversion = Date.now() - startConversion;
      console.log(`Data Conversion (Phase ${phase}): ${dataConversion}ms`);
      if (phase === 1) {
          setPhase1NodeIds(primaryNodes);
      }
      
      // Benchmark 3: Edge Preparation
      const startEdgePrep = Date.now();
      
      const edgesList = [];
      for (let i = 0; i < edgesTable.numRows; i++) {
          const sourceId = String(edgesTable.getChild('source_id').get(i));
          const targetId = String(edgesTable.getChild('target_id').get(i));
          
          if (nodeMap.has(sourceId) && nodeMap.has(targetId)) {
              const source = nodeMap.get(sourceId);
              const target = nodeMap.get(targetId);
              const influence = hasInfluence ? edgesTable.getChild('influence').get(i) : 1;
              const category = hasCategory ? edgesTable.getChild('category').get(i) : 'black';
              
              const width = 1 + (Math.min(Math.abs(influence), 8) / 8) * 3;
              const opacity = 0.4 + (Math.min(Math.abs(influence), 8) / 8) * 0.5;

              edgesList.push({
                  sourcePos: [source.x, source.y, 0],
                  targetPos: [target.x, target.y, 0],
                  color: [...(categoryColors[category] || [156, 163, 175]), opacity * 255],
                  width,
                  sourceId,
                  targetId
              });
          }
      }
      
      const edgePreparation = Date.now() - startEdgePrep;
      console.log(`Edge Preparation (Phase ${phase}): ${edgePreparation}ms`);
      const visibleEdges = edgesList.filter(edge => 
          primaryNodes.has(edge.sourceId) && primaryNodes.has(edge.targetId)
      );
      
      console.log(`Phase ${phase}: ${nodes.length} total nodes, ${primaryNodes.size} primary (visible)`);
      console.log(`Phase ${phase}: ${edgesList.length} total edges, ${visibleEdges.length} visible`);
      
      setGraphData({nodes, edges: visibleEdges});
      setPrimaryNodeIds(primaryNodes);
      setCurrentPhase(phase);
      setLoading(false);
      
      const totalTime = 
          metadata.backend_layout_time +
          arrowParsing +
          dataConversion +
          edgePreparation;
      
      const phaseData = {
          backend_layout_time: metadata.backend_layout_time,
          arrow_parsing: arrowParsing,
          data_conversion: dataConversion,
          edge_preparation: edgePreparation,
          total_time: totalTime,
          node_count: nodes.length,
          primary_count: primaryNodes.size,
          edge_count: edgesList.length,
          visible_edge_count: visibleEdges.length
      };
      
      setBenchmarks(prev => ({
          ...prev,
          [`phase${phase}`]: phaseData
      }));
      
      console.log(`Phase ${phase} Total Time: ${totalTime}ms`);
      
      // Send timing data back to backend
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({
              type: 'frontend_timings',
              phase: phase,
              arrow_parsing: arrowParsing,
              data_conversion: dataConversion,
              edge_preparation: edgePreparation,
              total_time: totalTime,
              node_count: nodes.length,
              primary_count: primaryNodes.size,
              edge_count: edgesList.length,
              visible_edge_count: visibleEdges.length
          }));
          console.log(`Sent Phase ${phase} timing data to backend`);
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
      getFillColor: d => {
        if (phase1NodeIds.has(d.id)) {
          return d.tagged ? [251, 191, 36, 255] : [252, 211, 77, 255]; // Amber variants (phase 1)
        }
        
        return d.tagged ? [16, 185, 129, 255] : [52, 211, 153, 255]; // Green variants (phase 2)
      },
      radiusMinPixels: 2,
      radiusMaxPixels: 50
    })
  ];
  // Chatgpt'd some css 
  const renderBenchmarkPanel = () => {
    const phase1 = benchmarks.phase1;
    const phase2 = benchmarks.phase2;
    
    return (
      <div style={{
        position: 'absolute',
        top: '10px',
        left: '10px',
        background: 'rgba(0,0,0,0.9)',
        color: 'white',
        padding: '15px',
        borderRadius: '8px',
        fontFamily: 'monospace',
        fontSize: '12px',
        maxWidth: '400px',
        minWidth: '300px'
      }}>
        <h3 style={{ margin: '0 0 10px 0' }}>
          Hierarchical Layout Benchmarks
          {currentPhase === 1 && <span style={{color: '#fbbf24'}}> (Phase 1/2)</span>}
          {currentPhase === 2 && <span style={{color: '#10b981'}}> (Phase 2/2 - Complete)</span>}
        </h3>
        <div style={{
          background: 'rgba(255,255,255,0.05)',
          padding: '8px',
          borderRadius: '4px',
          marginBottom: '10px',
          fontSize: '11px'
        }}>
          <div style={{fontWeight: 'bold', marginBottom: '4px'}}>Node Colors:</div>
          <div style={{display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '2px'}}>
            <div style={{width: '12px', height: '12px', borderRadius: '50%', background: '#fcd34d'}}></div>
            <span>Phase 1 (High Priority)</span>
          </div>
          <div style={{display: 'flex', alignItems: 'center', gap: '6px'}}>
            <div style={{width: '12px', height: '12px', borderRadius: '50%', background: '#34d399'}}></div>
            <span>Phase 2 (Added)</span>
          </div>
        </div>
        
        {phase1.node_count && (
          <>
            <div style={{background: 'rgba(251, 191, 36, 0.1)', padding: '10px', borderRadius: '4px', marginBottom: '10px'}}>
              <div style={{color: '#fbbf24', fontWeight: 'bold', marginBottom: '5px'}}>Phase 1</div>
              <div>Nodes: {phase1.primary_count} / {phase1.node_count} visible</div>
              <div>Edges: {phase1.visible_edge_count} / {phase1.edge_count} visible</div>
              <div style={{marginTop: '5px', paddingTop: '5px', borderTop: '1px solid rgba(255,255,255,0.2)'}}>
                <div>Backend: {phase1.backend_layout_time?.toFixed(2)}ms</div>
                <div>Arrow Parse: {phase1.arrow_parsing}ms</div>
                <div>Conversion: {phase1.data_conversion}ms</div>
                <div>Edge Prep: {phase1.edge_preparation}ms</div>
                <div style={{fontWeight: 'bold', marginTop: '3px'}}>Total: {phase1.total_time?.toFixed(2)}ms</div>
              </div>
            </div>
          </>
        )}
        
        {phase2.node_count && (
          <>
            <div style={{background: 'rgba(16, 185, 129, 0.1)', padding: '10px', borderRadius: '4px'}}>
              <div style={{color: '#10b981', fontWeight: 'bold', marginBottom: '5px'}}>Phase 2</div>
              <div>Nodes: {phase2.primary_count} / {phase2.node_count} visible</div>
              <div>Edges: {phase2.visible_edge_count} / {phase2.edge_count} visible</div>
              <div style={{marginTop: '5px', paddingTop: '5px', borderTop: '1px solid rgba(255,255,255,0.2)'}}>
                <div>Backend: {phase2.backend_layout_time?.toFixed(2)}ms</div>
                <div>Arrow Parse: {phase2.arrow_parsing}ms</div>
                <div>Conversion: {phase2.data_conversion}ms</div>
                <div>Edge Prep: {phase2.edge_preparation}ms</div>
                <div style={{fontWeight: 'bold', marginTop: '3px'}}>Total: {phase2.total_time?.toFixed(2)}ms</div>
              </div>
            </div>
            
            <div style={{marginTop: '10px', paddingTop: '10px', borderTop: '2px solid rgba(255,255,255,0.3)'}}>
              <div style={{fontWeight: 'bold', fontSize: '14px'}}>
                Combined: {(phase1.total_time + phase2.total_time).toFixed(2)}ms
              </div>
            </div>
          </>
        )}
      </div>
    );
  };

  return (
    <div style={{ width: '100vw', height: '100vh', position: 'fixed', top: 0, left: 0 }}>
      {loading && (
        <div style={{ padding: '20px', color: 'white' }}>
          Waiting for layout data...
        </div>
      )}
      <DeckGL 
        views={new OrthographicView()} 
        initialViewState={{target: [0, 0, 0], zoom: 0}} 
        controller={true} 
        layers={layers} 
        style={{background: '#1a1a2e'}}
      /> 
      {!loading && renderBenchmarkPanel()}
    </div>
  );
}

export default DeckGLBenchmark;
