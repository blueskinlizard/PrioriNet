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

const phaseColors = [
    { base: [252, 211, 77],  tagged: [251, 191, 36],  hex: '#fcd34d' },
    { base: [52,  211, 153], tagged: [16,  185, 129],  hex: '#34d399' },
    { base: [96,  165, 250], tagged: [59,  130, 246],  hex: '#60a5fa' },
    { base: [251, 113, 133], tagged: [244, 63,  94],   hex: '#fb7185' },
    { base: [192, 132, 252], tagged: [168, 85,  247],  hex: '#c084fc' },
    { base: [251, 146, 60],  tagged: [249, 115, 22],   hex: '#fb923c' },
    { base: [34,  211, 238], tagged: [6,   182, 212],  hex: '#22d3ee' },
    { base: [163, 230, 53],  tagged: [132, 204, 22],   hex: '#a3e635' },
];

const getPhaseColor = (phase) => phaseColors[(phase - 1) % phaseColors.length];

const DeckGLBenchmark = () => {
  const [graphData, setGraphData] = useState({ nodes: [], edges: [] });
  const [loading, setLoading] = useState(true);
  const [currentPhase, setCurrentPhase] = useState(0);
  const [totalPhases, setTotalPhases] = useState(null);
  const [benchmarks, setBenchmarks] = useState({});
  const [nodePhaseMap, setNodePhaseMap] = useState(new Map()); // Track phase 1/2 nodes for color

  const timingsRef = useRef({});
  const wsRef = useRef(null);
  const phaseRef = useRef(0);
  const nodePhaseMapRef = useRef(new Map());
  const accumulatedEdgesRef = useRef([]);
  const accumulatedNodesRef = useRef(new Map());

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
          if (metadata.phase_count) {
            setTotalPhases(metadata.phase_count);
          }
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

          const node = {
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
          };

          nodeMap.set(nodeId, node);
          accumulatedNodesRef.current.set(nodeId, node);

          if (isPrimary) {
              primaryNodes.add(nodeId);
          }
      }

      const nodes = Array.from(accumulatedNodesRef.current.values());
      const dataConversion = Date.now() - startConversion;
      console.log(`Data Conversion (Phase ${phase}): ${dataConversion}ms`);

      // Update nodePhaseMap: first phase to claim a node wins
      for (const nodeId of nodeMap.keys()) {
          if (!nodePhaseMapRef.current.has(nodeId)) {
              nodePhaseMapRef.current.set(nodeId, phase);
          }
      }
      setNodePhaseMap(new Map(nodePhaseMapRef.current));

      // Benchmark 3: Edge Preparation
      const startEdgePrep = Date.now();

      const edgesList = [];
      for (let i = 0; i < edgesTable.numRows; i++) {
          const sourceId = String(edgesTable.getChild('source_id').get(i));
          const targetId = String(edgesTable.getChild('target_id').get(i));

          if (accumulatedNodesRef.current.has(sourceId) && accumulatedNodesRef.current.has(targetId)) {
              const source = accumulatedNodesRef.current.get(sourceId);
              const target = accumulatedNodesRef.current.get(targetId);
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

      accumulatedEdgesRef.current = [...accumulatedEdgesRef.current, ...edgesList];

      const edgePreparation = Date.now() - startEdgePrep;
      console.log(`Edge Preparation (Phase ${phase}): ${edgePreparation}ms`);

      console.log(`Phase ${phase}: ${nodes.length} total nodes, ${primaryNodes.size} primary (visible)`);
      console.log(`Phase ${phase}: ${edgesList.length} new edges, ${accumulatedEdgesRef.current.length} total`);

      setGraphData({ nodes, edges: accumulatedEdgesRef.current });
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
          visible_edge_count: edgesList.length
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
              visible_edge_count: edgesList.length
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
        const assignedPhase = nodePhaseMap.get(d.id) ?? d.phase;
        const color = getPhaseColor(assignedPhase);
        return [...(d.tagged ? color.tagged : color.base), 255];
      },
      radiusMinPixels: 2,
      radiusMaxPixels: 50
    })
  ];
  // Chatgpt'd some css
  const renderBenchmarkPanel = () => {
    const phaseCount = totalPhases ?? currentPhase;
    const completedPhases = Object.keys(benchmarks).length;
    const allDone = completedPhases === phaseCount;
    const combinedTotal = Object.values(benchmarks).reduce((sum, p) => sum + (p.total_time ?? 0), 0);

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
        minWidth: '300px',
        maxHeight: 'calc(100vh - 20px)',
        overflowY: 'auto',
      }}>
        <h3 style={{ margin: '0 0 10px 0' }}>
          Hierarchical Layout Benchmarks
          <span style={{ color: allDone ? getPhaseColor(phaseCount).hex : getPhaseColor(currentPhase).hex }}>
            {` (${currentPhase === phaseCount && currentPhase > 1 ? 'Stitch' : `Phase ${currentPhase}`}/${phaseCount}${allDone ? ' - Complete' : ''})`}
          </span>
        </h3>

        <div style={{
          background: 'rgba(255,255,255,0.05)',
          padding: '8px',
          borderRadius: '4px',
          marginBottom: '10px',
          fontSize: '11px'
        }}>
          <div style={{fontWeight: 'bold', marginBottom: '4px'}}>Node Colors:</div>
          {Array.from({ length: phaseCount }, (_, i) => {
            const p = i + 1;
            const color = getPhaseColor(p);
            return (
              <div key={p} style={{display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '2px'}}>
                <div style={{width: '12px', height: '12px', borderRadius: '50%', background: color.hex}}></div>
                <span>{p === phaseCount ? 'Stitch Phase' : p === 1 ? 'Phase 1 (High Priority)' : `Phase ${p} (Added)`}</span>
              </div>
            );
          })}
        </div>

        {Array.from({ length: phaseCount }, (_, i) => {
          const p = i + 1;
          const phaseData = benchmarks[`phase${p}`];
          const color = getPhaseColor(p);
          if (!phaseData?.node_count) return null;
          return (
            <div key={p} style={{
              background: `rgba(${color.base.join(',')}, 0.1)`,
              padding: '10px',
              borderRadius: '4px',
              marginBottom: '10px'
            }}>
              <div style={{color: color.hex, fontWeight: 'bold', marginBottom: '5px'}}>{p === phaseCount ? 'Stitch Phase' : `Phase ${p}`}</div>
              <div>Nodes: {phaseData.primary_count} / {phaseData.node_count} visible</div>
              <div>Edges: {phaseData.visible_edge_count} / {phaseData.edge_count} visible</div>
              <div style={{marginTop: '5px', paddingTop: '5px', borderTop: '1px solid rgba(255,255,255,0.2)'}}>
                <div>Backend: {phaseData.backend_layout_time?.toFixed(2)}ms</div>
                <div>Arrow Parse: {phaseData.arrow_parsing}ms</div>
                <div>Conversion: {phaseData.data_conversion}ms</div>
                <div>Edge Prep: {phaseData.edge_preparation}ms</div>
                <div style={{fontWeight: 'bold', marginTop: '3px'}}>Total: {phaseData.total_time?.toFixed(2)}ms</div>
              </div>
            </div>
          );
        })}

        {allDone && phaseCount > 1 && (
          <div style={{marginTop: '10px', paddingTop: '10px', borderTop: '2px solid rgba(255,255,255,0.3)'}}>
            <div style={{fontWeight: 'bold', fontSize: '14px'}}>
              Combined: {combinedTotal.toFixed(2)}ms
            </div>
          </div>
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
