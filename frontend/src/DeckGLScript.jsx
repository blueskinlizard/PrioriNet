import React, { useState, useEffect, useRef, useCallback } from 'react';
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

const SCREENSHOT_MODE = new URLSearchParams(window.location.search).has('screenshot');

const DeckGLBenchmark = () => {
  const [graphData, setGraphData] = useState({ nodes: [], edges: [] });
  const [loading, setLoading] = useState(true);
  const [currentPhase, setCurrentPhase] = useState(0);
  const [totalPhases, setTotalPhases] = useState(null);
  const [benchmarks, setBenchmarks] = useState({});
  const [nodePhaseMap, setNodePhaseMap] = useState(new Map());
  const [hoveredNodeId, setHoveredNodeId] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [hiddenPhases, setHiddenPhases] = useState(new Set());

  const [viewState, setViewState] = useState({ target: [0, 0, 0], zoom: 0 });

  const edgeOpacityRef = useRef(0.15);
  const adjacencyRef = useRef(new Map());
  const timingsRef = useRef({});
  const wsRef = useRef(null);
  const nodePhaseMapRef = useRef(new Map());
  const accumulatedEdgesRef = useRef([]);
  const accumulatedNodesRef = useRef(new Map());

  const fitBounds = useCallback(() => {
    const nodes = Array.from(accumulatedNodesRef.current.values());
    if (nodes.length === 0) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodes) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const W = window.innerWidth;
    const H = window.innerHeight;
    const padding = 0.9;
    const zoom = Math.log2(Math.min(W / rangeX, H / rangeY) * padding);
    setViewState({ target: [cx, cy, 0], zoom });
  }, []);

  const buildAdjacency = useCallback((edges) => {
    const adj = new Map();
    for (const e of edges) {
      if (!adj.has(e.sourceId)) adj.set(e.sourceId, new Set());
      if (!adj.has(e.targetId)) adj.set(e.targetId, new Set());
      adj.get(e.sourceId).add(e.targetId);
      adj.get(e.targetId).add(e.sourceId);
    }
    adjacencyRef.current = adj;
  }, []);

  useEffect(() => {
    if (!SCREENSHOT_MODE) return;
    window.__priorinetSetHiddenPhases = (arr) => {
      setHiddenPhases(new Set(Array.isArray(arr) ? arr : []));
    };
    window.__priorinetShowOnlyPhase = (p) => {
      const total = window.__priorinetTotalPhases || 0;
      const hide = [];
      for (let i = 1; i <= total; i++) if (i !== p) hide.push(i);
      setHiddenPhases(new Set(hide));
    };
    window.__priorinetShowAllPhases = () => setHiddenPhases(new Set());
    window.__priorinetFitBounds = () => fitBounds();
    return () => {
      delete window.__priorinetSetHiddenPhases;
      delete window.__priorinetShowOnlyPhase;
      delete window.__priorinetShowAllPhases;
      delete window.__priorinetFitBounds;
    };
  }, [fitBounds]);

  useEffect(() => {
      let cancelled = false;

      function connect() {
        if (cancelled) return;
        const wsPort = import.meta.env.VITE_WS_PORT || '8765';
        const ws = new WebSocket(`ws://localhost:${wsPort}/ws`);
        wsRef.current = ws;

        let currentMetadata = null;
        let layoutBuffer = null;
        let edgesBuffer = null;

        ws.binaryType = 'arraybuffer';
        ws.onopen = () => {};

        ws.onmessage = async (event) => {
          if (typeof event.data === 'string') {
            const metadata = JSON.parse(event.data);
            currentMetadata = metadata;
            timingsRef.current.backend_layout_time = metadata.backend_layout_time;
            timingsRef.current.current_phase = metadata.phase;
            if (metadata.phase_count) { setTotalPhases(metadata.phase_count); window.__priorinetTotalPhases = metadata.phase_count; }
            if (metadata.edge_opacity != null) edgeOpacityRef.current = metadata.edge_opacity;
          } else {
            if (!layoutBuffer) {
              layoutBuffer = event.data;
            } else if (!edgesBuffer) {
              edgesBuffer = event.data;
              processArrowData(layoutBuffer, edgesBuffer, currentMetadata);
              layoutBuffer = null;
              edgesBuffer = null;
              currentMetadata = null;
            }
          }
        };

        ws.onerror = () => {};
        ws.onclose = () => {
          if (!cancelled && (window.__priorinetPhaseReady || 0) < (window.__priorinetTotalPhases || Infinity)) {
            setTimeout(connect, 500);
          }
        };
      }

      connect();
      return () => {
        cancelled = true;
        wsRef.current?.close();
      };
    }, []);

    const processArrowData = (layoutBuffer, edgesBuffer, metadata) => {
      const phase = metadata.phase;
      console.log(`Processing Phase ${phase} Arrow data...`);

      const startParse = Date.now();
      const layoutTable = window.Arrow.tableFromIPC(new Uint8Array(layoutBuffer));
      const edgesTable  = window.Arrow.tableFromIPC(new Uint8Array(edgesBuffer));
      const arrowParsing = Date.now() - startParse;

      const startConversion = Date.now();
      const nodeMap      = new Map();
      const primaryNodes = new Set();

      const hasCategory  = edgesTable.schema.fields.some(f => f.name === 'category');
      const hasInfluence = edgesTable.schema.fields.some(f => f.name === 'influence');
      const hasPrimary   = layoutTable.schema.fields.some(f => f.name === 'is_primary');

      const CORE_FIELDS = new Set(['node_id', 'x', 'y', 'mass', 'is_primary', 'tagged', 'reactive', 'max_speed']);
      const extraFields = layoutTable.schema.fields
          .map(f => f.name)
          .filter(name => !CORE_FIELDS.has(name));

      const colNodeId    = layoutTable.getChild('node_id');
      const colMass      = layoutTable.getChild('mass');
      const colIsPrimary = layoutTable.getChild('is_primary');
      const colTagged    = layoutTable.getChild('tagged');
      const colReactive  = layoutTable.getChild('reactive');
      const colMaxSpeed  = layoutTable.getChild('max_speed');
      const colX         = layoutTable.getChild('x');
      const colY         = layoutTable.getChild('y');
      const extraCols    = extraFields.map(name => [name, layoutTable.getChild(name)]);

      for (let i = 0; i < layoutTable.numRows; i++) {
          const nodeId   = String(colNodeId.get(i));
          const nodeMass = colMass?.get(i) || 17;
          const nodeSize = Math.max(5, nodeMass / 2);
          const isPrimary = hasPrimary ? colIsPrimary.get(i) : true;

          const features = {};
          for (const [name, col] of extraCols) {
              const val = col?.get(i);
              if (val != null) features[name] = val;
          }

          const node = {
              id: nodeId,
              label: `node_${nodeId}`,
              mass: nodeMass,
              size: nodeSize,
              tagged:    colTagged?.get(i),
              reactive:  colReactive?.get(i),
              max_speed: colMaxSpeed?.get(i),
              x: colX.get(i),
              y: colY.get(i),
              isPrimary,
              phase,
              features,
          };
          nodeMap.set(nodeId, node);
          accumulatedNodesRef.current.set(nodeId, node);
          if (isPrimary) primaryNodes.add(nodeId);
      }

      const nodes = Array.from(accumulatedNodesRef.current.values());
      const dataConversion = Date.now() - startConversion;

      for (const nodeId of nodeMap.keys()) {
          if (!nodePhaseMapRef.current.has(nodeId))
              nodePhaseMapRef.current.set(nodeId, phase);
      }
      setNodePhaseMap(new Map(nodePhaseMapRef.current));

      const startEdgePrep = Date.now();

      const edgesList = [];
      const colSource    = edgesTable.getChild('source_id');
      const colTarget    = edgesTable.getChild('target_id');
      const colInfluence = hasInfluence ? edgesTable.getChild('influence') : null;
      const colCategory  = hasCategory  ? edgesTable.getChild('category')  : null;
      const accNodes     = accumulatedNodesRef.current;

      for (let i = 0; i < edgesTable.numRows; i++) {
          const sourceId = String(colSource.get(i));
          const targetId = String(colTarget.get(i));

          const source = accNodes.get(sourceId);
          const target = accNodes.get(targetId);
          if (source !== undefined && target !== undefined) {
              const influence = colInfluence ? colInfluence.get(i) : 1;
              const category  = colCategory  ? colCategory.get(i)  : 'black';
              const width     = 1 + (Math.min(Math.abs(influence), 8) / 8) * 3;

              edgesList.push({
                  sourcePos: [source.x, source.y, 0],
                  targetPos: [target.x, target.y, 0],
                  rgb: categoryColors[category] || [156, 163, 175],
                  width,
                  sourceId,
                  targetId,
              });
          }
      }

      accumulatedEdgesRef.current = [...accumulatedEdgesRef.current, ...edgesList];
      buildAdjacency(accumulatedEdgesRef.current);

      const edgePreparation = Date.now() - startEdgePrep;


      setGraphData({ nodes, edges: accumulatedEdgesRef.current });
      setCurrentPhase(phase);
      setLoading(false);

      if (SCREENSHOT_MODE) {
        const ready = (window.__priorinetPhaseReady || 0) + 1;
        window.__priorinetPhaseReady = ready;
        if (ready >= window.__priorinetTotalPhases) {
          fitBounds();
        }
        window.dispatchEvent(new CustomEvent('priorinet:phase_ready', { detail: { phase } }));
      }

      const totalTime =
          metadata.backend_layout_time + arrowParsing + dataConversion + edgePreparation;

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

      setBenchmarks(prev => ({ ...prev, [`phase${phase}`]: phaseData }));


      if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({
              type: 'frontend_timings',
              phase,
              arrow_parsing: arrowParsing,
              data_conversion: dataConversion,
              edge_preparation: edgePreparation,
              total_time: totalTime,
              node_count: nodes.length,
              primary_count: primaryNodes.size,
              edge_count: edgesList.length,
              visible_edge_count: edgesList.length
          }));
      }
  };

  const onNodeHover = useCallback(({ object }) => {
    setHoveredNodeId(object ? object.id : null);
  }, []);

  const onNodeClick = useCallback(({ object }) => {
    setSelectedNode(prev => (object && prev?.id !== object.id) ? object : null);
  }, []);

  const getEdgeColor = useCallback((d) => {
    const base = edgeOpacityRef.current;
    if (hoveredNodeId === null) return [...d.rgb, Math.round(base * 255)];
    const isIncident = d.sourceId === hoveredNodeId || d.targetId === hoveredNodeId;
    const alpha = isIncident ? 255 : Math.round(base * 0.4 * 255);
    return [...d.rgb, alpha];
  }, [hoveredNodeId]);

  const visibleNodes = hiddenPhases.size === 0
    ? graphData.nodes
    : graphData.nodes.filter(n => !hiddenPhases.has(nodePhaseMap.get(n.id) ?? n.phase));

  const visibleEdges = hiddenPhases.size === 0
    ? graphData.edges
    : graphData.edges.filter(e =>
        !hiddenPhases.has(nodePhaseMap.get(e.sourceId) ?? 0) &&
        !hiddenPhases.has(nodePhaseMap.get(e.targetId) ?? 0)
      );

  const layers = [
    new LineLayer({
      id: 'edges',
      data: visibleEdges,
      getSourcePosition: d => d.sourcePos,
      getTargetPosition: d => d.targetPos,
      getColor: getEdgeColor,
      getWidth: d => d.width,
      widthMinPixels: 1,
      updateTriggers: {
        getColor: hoveredNodeId,
        data: hiddenPhases,
      },
    }),
    new ScatterplotLayer({
      id: 'nodes',
      data: visibleNodes,
      getPosition: d => [d.x, d.y, 0],
      getRadius: d => d.size,
      getFillColor: d => {
        if (selectedNode?.id === d.id) return [255, 255, 255, 255];
        const assignedPhase = nodePhaseMap.get(d.id) ?? d.phase;
        const color = getPhaseColor(assignedPhase);
        return [...(d.tagged ? color.tagged : color.base), 255];
      },
      getRadius: d => selectedNode?.id === d.id ? d.size * 1.6 : d.size,
      radiusMinPixels: 2,
      radiusMaxPixels: 50,
      pickable: true,
      onHover: onNodeHover,
      onClick: onNodeClick,
      updateTriggers: {
        getFillColor: [nodePhaseMap, selectedNode],
        getRadius: selectedNode,
        data: hiddenPhases,
      },
    }),
  ];

  const renderBenchmarkPanel = () => {
    const phaseCount      = totalPhases ?? currentPhase;
    const completedPhases = Object.keys(benchmarks).length;
    const allDone         = completedPhases === phaseCount;
    const combinedTotal   = Object.values(benchmarks).reduce((sum, p) => sum + (p.total_time ?? 0), 0);
    const activeColor     = allDone ? getPhaseColor(phaseCount).hex : getPhaseColor(currentPhase).hex;

    return (
      <div style={{
        position: 'absolute',
        top: '10px',
        left: '10px',
        fontFamily: 'monospace',
        fontSize: '12px',
      }}>
        {sidebarCollapsed && (
          <button
            onClick={() => setSidebarCollapsed(false)}
            title="Expand benchmarks"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: 'rgba(0,0,0,0.85)',
              color: activeColor,
              border: `1px solid ${activeColor}40`,
              borderRadius: '6px',
              padding: '7px 10px',
              cursor: 'pointer',
              fontFamily: 'monospace',
              fontSize: '12px',
              fontWeight: 'bold',
              letterSpacing: '0.03em',
              backdropFilter: 'blur(4px)',
              whiteSpace: 'nowrap',
            }}
          >
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <rect x="1" y="2" width="10" height="1.5" rx="0.75" fill="currentColor"/>
              <rect x="1" y="5.25" width="10" height="1.5" rx="0.75" fill="currentColor"/>
              <rect x="1" y="8.5" width="10" height="1.5" rx="0.75" fill="currentColor"/>
            </svg>
            Benchmarks
            <span style={{ opacity: 0.6, fontWeight: 'normal' }}>
              Phase {currentPhase}/{phaseCount}
            </span>
          </button>
        )}

        {!sidebarCollapsed && (
          <div style={{
            background: 'rgba(0,0,0,0.9)',
            color: 'white',
            padding: '15px',
            borderRadius: '8px',
            maxWidth: '400px',
            minWidth: '300px',
            maxHeight: 'calc(100vh - 20px)',
            overflowY: 'auto',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
              <h3 style={{ margin: 0 }}>
                Hierarchical Layout Benchmarks
                <span style={{ color: activeColor }}>
                  {` (${currentPhase === phaseCount && currentPhase > 1 ? 'Stitch' : `Phase ${currentPhase}`}/${phaseCount}${allDone ? ' - Complete' : ''})`}
                </span>
              </h3>
              <button
                onClick={() => setSidebarCollapsed(true)}
                title="Collapse"
                style={{
                  background: 'rgba(255,255,255,0.08)',
                  border: '1px solid rgba(255,255,255,0.15)',
                  color: 'rgba(255,255,255,0.7)',
                  borderRadius: '4px',
                  width: '24px',
                  height: '24px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: 'pointer',
                  flexShrink: 0,
                  marginLeft: '8px',
                  fontSize: '14px',
                  lineHeight: 1,
                  padding: 0,
                  transition: 'background 0.15s, color 0.15s',
                }}
                onMouseEnter={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.15)'; e.currentTarget.style.color = 'white'; }}
                onMouseLeave={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.08)'; e.currentTarget.style.color = 'rgba(255,255,255,0.7)'; }}
              >
                ‹
              </button>
            </div>

            <div style={{
              background: 'rgba(255,255,255,0.05)',
              padding: '8px',
              borderRadius: '4px',
              marginBottom: '10px',
              fontSize: '11px'
            }}>
              <div style={{ fontWeight: 'bold', marginBottom: '4px' }}>Node Colors:</div>
              {Array.from({ length: phaseCount }, (_, i) => {
                const p = i + 1;
                const color = getPhaseColor(p);
                const hidden = hiddenPhases.has(p);
                return (
                  <div
                    key={p}
                    onClick={() => setHiddenPhases(prev => {
                      const next = new Set(prev);
                      next.has(p) ? next.delete(p) : next.add(p);
                      return next;
                    })}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                      marginBottom: '2px',
                      cursor: 'pointer',
                      opacity: hidden ? 0.4 : 1,
                      userSelect: 'none',
                      padding: '2px 4px',
                      borderRadius: '3px',
                      transition: 'opacity 0.15s, background 0.15s',
                    }}
                    onMouseEnter={e => e.currentTarget.style.background = 'rgba(255,255,255,0.08)'}
                    onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                  >
                    <div style={{
                      width: '12px', height: '12px', borderRadius: '50%',
                      background: hidden ? '#444' : color.hex,
                      transition: 'background 0.15s',
                      flexShrink: 0,
                    }} />
                    <span style={{ textDecoration: hidden ? 'line-through' : 'none' }}>
                      {p === phaseCount ? 'Stitch Phase' : p === 1 ? 'Phase 1 (High Priority)' : `Phase ${p} (Added)`}
                    </span>
                    <span style={{ marginLeft: 'auto', opacity: 0.5, fontSize: '10px' }}>
                      {hidden ? 'hidden' : ''}
                    </span>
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
                  <div style={{ color: color.hex, fontWeight: 'bold', marginBottom: '5px' }}>
                    {p === phaseCount ? 'Stitch Phase' : `Phase ${p}`}
                  </div>
                  <div>Nodes: {phaseData.primary_count} / {phaseData.node_count} visible</div>
                  <div>Edges: {phaseData.visible_edge_count} / {phaseData.edge_count} visible</div>
                  <div style={{ marginTop: '5px', paddingTop: '5px', borderTop: '1px solid rgba(255,255,255,0.2)' }}>
                    <div>Backend: {phaseData.backend_layout_time?.toFixed(2)}ms</div>
                    <div>Arrow Parse: {phaseData.arrow_parsing}ms</div>
                    <div>Conversion: {phaseData.data_conversion}ms</div>
                    <div>Edge Prep: {phaseData.edge_preparation}ms</div>
                    <div style={{ fontWeight: 'bold', marginTop: '3px' }}>Total: {phaseData.total_time?.toFixed(2)}ms</div>
                  </div>
                </div>
              );
            })}

            {allDone && phaseCount > 1 && (
              <div style={{ marginTop: '10px', paddingTop: '10px', borderTop: '2px solid rgba(255,255,255,0.3)' }}>
                <div style={{ fontWeight: 'bold', fontSize: '14px' }}>
                  Combined: {combinedTotal.toFixed(2)}ms
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  const renderNodePanel = () => {
    if (!selectedNode) return null;
    const phase = nodePhaseMap.get(selectedNode.id) ?? selectedNode.phase;
    const color = getPhaseColor(phase);

    const coreRows = [
      { label: 'Node ID',  value: selectedNode.id },
      { label: 'Phase',    value: phase },
      { label: 'Mass',     value: selectedNode.mass?.toFixed(3) ?? '—' },
      { label: 'Position', value: `(${selectedNode.x?.toFixed(1)}, ${selectedNode.y?.toFixed(1)})` },
    ];

    const featureRows = Object.entries(selectedNode.features ?? {}).map(([k, v]) => ({
      label: k.replace(/_/g, ' '),
      value: typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(4)) : String(v),
      key: k,
    }));

    const isPcaScore = k => k === 'pc1' || k === 'pc1_graph';
    const isGraphMetric = k => ['pagerank', 'degree_centrality', 'eigenvector_centrality', 'betweenness_centrality'].some(m => k.includes(m));

    return (
      <div style={{
        position: 'absolute',
        bottom: '16px',
        right: '16px',
        background: 'rgba(0,0,0,0.92)',
        color: 'white',
        fontFamily: 'monospace',
        fontSize: '12px',
        borderRadius: '8px',
        minWidth: '260px',
        maxWidth: '340px',
        border: `1px solid ${color.hex}40`,
        overflow: 'hidden',
      }}>
        <div style={{
          background: `rgba(${color.base.join(',')}, 0.2)`,
          borderBottom: `1px solid ${color.hex}40`,
          padding: '10px 14px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}>
          <span style={{ fontWeight: 'bold', color: color.hex }}>
            Node {selectedNode.id}
          </span>
          <button
            onClick={() => setSelectedNode(null)}
            style={{
              background: 'none', border: 'none', color: 'rgba(255,255,255,0.5)',
              cursor: 'pointer', fontSize: '16px', lineHeight: 1, padding: 0,
            }}
          >×</button>
        </div>

        <div style={{ padding: '10px 14px' }}>
          {coreRows.map(({ label, value }) => (
            <div key={label} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
              <span style={{ color: 'rgba(255,255,255,0.5)' }}>{label}</span>
              <span>{value}</span>
            </div>
          ))}

          {featureRows.length > 0 && (
            <>
              <div style={{ borderTop: '1px solid rgba(255,255,255,0.1)', margin: '8px 0' }} />
              {featureRows.map(({ label, value, key }) => (
                <div key={key} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                  <span style={{
                    color: isPcaScore(key) ? color.hex
                         : isGraphMetric(key) ? '#94a3b8'
                         : 'rgba(255,255,255,0.5)',
                  }}>{label}</span>
                  <span style={{ fontWeight: isPcaScore(key) ? 'bold' : 'normal' }}>{value}</span>
                </div>
              ))}
            </>
          )}
        </div>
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
        viewState={viewState}
        onViewStateChange={({ viewState: vs }) => setViewState(vs)}
        controller={{ dragPan: true, dragRotate: true, doubleClickZoom: true, touchRotate: true }}
        layers={layers}
        style={{ background: '#1a1a2e' }}
      />
      {!loading && !SCREENSHOT_MODE && renderBenchmarkPanel()}
      {!loading && !SCREENSHOT_MODE && renderNodePanel()}
    </div>
  );
};

export default DeckGLBenchmark;
