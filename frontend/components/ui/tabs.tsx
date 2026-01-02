
import * as React from "react"

const TabsContext = React.createContext<{ value: string; onValueChange: (v: string) => void } | null>(null);

const Tabs = ({ value, onValueChange, children, className }: any) => {
    return (
        <TabsContext.Provider value={{ value, onValueChange }}>
            <div className={className}>{children}</div>
        </TabsContext.Provider>
    )
}

const TabsList = ({ children, className }: any) => <div className={`inline-flex h-9 items-center justify-center rounded-lg bg-slate-100 p-1 text-slate-500 ${className || ''}`}>{children}</div>

const TabsTrigger = ({ value, children, className }: any) => {
    const ctx = React.useContext(TabsContext);
    const isActive = ctx?.value === value;
    return (
        <button
            className={`inline-flex items-center justify-center whitespace-nowrap rounded-md px-3 py-1 text-sm font-medium ring-offset-background transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50 ${isActive ? 'bg-white text-slate-950 shadow' : ''} ${className || ''}`}
            onClick={() => ctx?.onValueChange(value)}
            data-state={isActive ? 'active' : 'inactive'}
        >
            {children}
        </button>
    )
}

const TabsContent = ({ value, children, className }: any) => {
    const ctx = React.useContext(TabsContext);
    if (ctx?.value !== value) return null;
    return <div className={`mt-2 ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 ${className || ''}`}>{children}</div>
}

export { Tabs, TabsList, TabsTrigger, TabsContent }
