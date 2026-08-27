import { useState } from 'react'
import './App.css'
import GraphVisualizer from './DeckGLScript'

function App() {
  const [count, setCount] = useState(0)

  return (
  <GraphVisualizer></GraphVisualizer>
  )
}

export default App
