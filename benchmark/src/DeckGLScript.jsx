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

  useEffect(() => {
    console.log('Starting to poll for graph-ready.json...');
    
    const checkGraphReady = async () => {
      try {
        console.log('Checking for graph-ready.json...');
        const response = await fetch('/graph-ready.json?t=' + Date.now());
        console.log('Response status:', response.status, response.ok);
        
        if (response.ok) {
          const data = await response.json();
          console.log('Got data:', data);
          
          if (data.status === 'ready' && !hasLoadedRef.current) {
            console.log('Graph is ready! Loading CSV...');
            hasLoadedRef.current = true;
            
            timingsRef.current.backend_layout_time = data.backend_layout_time;
            
            loadAndProcessData();
            return true;
          }
        }
      } catch (e) {
        console.log('Error fetching graph-ready.json:', e.message);
      }
      return false;
    };

    const interval = setInterval(async () => {
      const ready = await checkGraphReady();
      if (ready) {
        console.log('Clearing interval');
        clearInterval(interval);
      }
    }, 100);

    return () => {
      console.log('Cleaning up interval');
      clearInterval(interval);
    };
  }, []);

  const loadAndProcessData = async () => {
    console.log('Starting loadAndProcessData...');
    
    // Benchmark 1: Edge Loading & Parsing
    const startEdgeParse = Date.now();

    const edgesList = [];
    const neededNodeIds = new Set();
    const nodeMap = new Map();
      
    await new Promise((resolve) => {
      Papa.parse('/dataset_2/dataset_edges.csv', {
        download: true,
        header: true,
        dynamicTyping: true,
        step: (row) => {
          if (edgesList.length >= edgeLimit) return;
          
          const row_data = row.data;
          const sourceId = String(row_data.source_id);
          const targetId = String(row_data.target_id);
          
          edgesList.push({
            source: sourceId,
            target: targetId,
            influence: row_data.influence,
            derivative: row_data.derivative,
            category: row_data.category
          });
          
          neededNodeIds.add(sourceId);
          neededNodeIds.add(targetId);
        },
        complete: () => {
          resolve();
        }
      });
    });
    
    timingsRef.current.edge_parsing = Date.now() - startEdgeParse;
    console.log(`Edge Parsing: ${timingsRef.current.edge_parsing}ms`);

    // Benchmark 2: Node Loading & Parsing
    const startNodeParse = Date.now();

    await new Promise((resolve) => {
      Papa.parse('/calculated_layout.csv', {
        download: true,
        header: true,
        dynamicTyping: true,
        step: (row, parser) => {
          const row_data = row.data;
          const nodeId = String(row_data.node_id);
          
          if (neededNodeIds.has(nodeId)) {
            const nodeMass = row_data.mass || 17;
            const nodeSize = Math.max(5, nodeMass / 2);
            
            nodeMap.set(nodeId, {
              id: nodeId,
              label: `node_${row_data.node_id}`,
              mass: nodeMass,
              size: nodeSize,
              tagged: row_data.tagged,
              reactive: row_data.reactive,
              max_speed: row_data.max_speed,
              x: row_data.x,
              y: row_data.y
            });
          }
          
          if (nodeMap.size === neededNodeIds.size) {
            console.log(`Aborting after finding all ${nodeMap.size} nodes`);
            parser.abort();
          }
        },
        complete: () => {
          resolve();
        }
      });
    });

    const nodes = Array.from(nodeMap.values());
    
    timingsRef.current.node_parsing = Date.now() - startNodeParse;
    console.log(`Node Parsing: ${timingsRef.current.node_parsing}ms`);
      
    // Benchmark 3: Data Transformation
    const startTransform = Date.now();
    
    const filteredEdges = edgesList.filter(edge => nodeMap.has(edge.source) && nodeMap.has(edge.target));
      
    const edgesWithNodes = filteredEdges.map(edge => ({
      source: nodeMap.get(edge.source),
      target: nodeMap.get(edge.target),
      influence: edge.influence,
      category: edge.category,
      derivative: edge.derivative
    }));
    
    timingsRef.current.data_transformation = Date.now() - startTransform;
    console.log(`Data Transformation: ${timingsRef.current.data_transformation}ms`);

    // Benchmark 4: Edge Preparation
    const startEdgePrep = Date.now();
    
    const edges = edgesWithNodes.map((edge) => {
      const source = edge.source;
      const target = edge.target;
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
      timingsRef.current.edge_parsing +
      timingsRef.current.node_parsing +
      timingsRef.current.data_transformation +
      timingsRef.current.edge_preparation;
    console.log(`Frontend Total Time (signal to render): ${timingsRef.current.total_time}ms`); // Total time from signal received to render complete
    
    setBenchmarks({
      ...timingsRef.current,
      node_count: nodes.length,
      edge_count: edges.length
    });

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
          <div>Edge Parsing: {benchmarks.edge_parsing}ms</div>
          <div>Node Parsing: {benchmarks.node_parsing}ms</div>
          <div>Data Transform: {benchmarks.data_transformation}ms</div>
          <div>Edge Prep: {benchmarks.edge_preparation}ms</div>
          <hr style={{ margin: '10px 0' }} />
          <div><strong>Total (layout start->render): {benchmarks.total_time}ms</strong></div>
        </div>
      )}
    </div>
  );
}

export default DeckGLBenchmark;
