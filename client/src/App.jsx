import { Route, Routes } from 'react-router-dom'
function App() {
  return (
    <Routes>
      <Route path="/" element={ } >
        <Route index element={ } />
        <Route path=" " element={ } />
      </Route>
      <Route path='*' element={ } />
    </Routes>
  )
}
export default App